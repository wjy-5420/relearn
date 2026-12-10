"""Evaluate a frozen MCDD checkpoint with recall-first thresholds by product category."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import csv
from html import escape
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

from relearn.data.transforms import prepare
from train_mcdd import ROOT, MCDD, evaluation_loader, restore_inputs, score_batches, selected_manifest


def group_products(rows):
    products = defaultdict(list)
    for row in rows:
        products[row["category"], row["product_id"]].append(row)
    for (category, product_id), items in products.items():
        if len(items) != 5 or {r["view"] for r in items} != {"C1", "C2", "C3", "C4", "C5"}:
            raise ValueError(f"Incomplete product views: {product_id}")
        (label,) = {r["product_label"] for r in items}
        highest = max(items, key=lambda r: r["score"])
        yield {"category": category, "product_id": product_id, "label": label,
               "score": highest["score"], "peak_view": highest["view"], "peak_image_id": highest["image_id"]}


def calibrate(rows):
    categories = defaultdict(list)
    for row in rows:
        categories[row["category"]].append(row)
    return {category: min(row["score"] for row in group if row["label"] == 1)
            for category, group in sorted(categories.items())}


def floor_candidates(rows, floor, *, curves=None):
    groups = defaultdict(list)
    for row in rows:
        groups[row["category"]].append(row)
    audits = {}
    for category, group in sorted(groups.items()):
        ordered = sorted(group, key=lambda row: -row["score"])
        positives = sum(row["label"] for row in ordered)
        tp = 0
        candidates = []
        for count, row in enumerate(ordered, 1):
            tp += row["label"]
            score = row["score"]
            if count < len(ordered) and ordered[count]["score"] == score:
                continue
            candidates.append({
                "threshold": score, "precision": tp / count,
                "recall": tp / max(positives, 1), "f1": 2 * tp / (count + positives),
                "tp": tp, "fp": count - tp, "fn": positives - tp,
            })
        if curves is not None:
            curves[category] = candidates
        best = max(candidates, key=lambda x: (x["f1"], x["recall"], x["threshold"]))
        selected = max((x for x in candidates if x["f1"] >= floor),
                       key=lambda x: (x["recall"], x["f1"], x["threshold"]), default=None)
        audits[category] = {"selected": selected, "max_f1_point": best}
    return audits


def write_floor_audit(output, audits, floor, sha, digest, atomic_json):
    atomic_json(output / "validation_floor.json", {
        "source_split": "validation", "checkpoint_sha256": sha,
        "validation_ids_sha256": digest, "floor": floor, "results": audits,
    })
    rows = []
    for scope, categories in audits.items():
        for category, item in categories.items():
            rows.append(dict(scope=scope, category=category, feasible=item["selected"] is not None,
                             **{f"selected_{k}": (item["selected"] or {}).get(k) for k in item["max_f1_point"]},
                             **{f"best_{k}": v for k, v in item["max_f1_point"].items()}))
    write_csv(output / "validation_floor.csv", rows)
    names = list(audits["image"])
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10, 6))
    for index, (scope, label) in enumerate((("image", "View"), ("product", "Product (Max C1–C5)"))):
        ax.barh(y + (index - .5) * .35, [audits[scope][n]["max_f1_point"]["f1"] for n in names],
                height=.32, label=label)
    ax.axvline(floor, color="#a02635", linestyle="--", label=f"F1 floor {floor:.0%}")
    ax.set(yticks=y, yticklabels=names, xlim=(0, 1), xlabel="Maximum Validation F1",
           title="MCDD | Validation feasibility by category")
    ax.invert_yaxis()
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output / "validation_max_f1.png", dpi=180)
    plt.close(fig)


def write_threshold_curves(output, curves, audits, floor):
    all_scores = [point["threshold"] for scope in curves.values()
                  for group in scope.values() for point in group]
    left = min(all_scores) - .005
    right = max(all_scores) + .005
    rows = []
    for scope, label in (("image", "View (individual images)"),
                         ("product", "Product (Max C1–C5)")):
        fig, axes = plt.subplots(2, 5, figsize=(16, 7), sharex=True, sharey=True)
        for ax, (name, group) in zip(axes.flat, curves[scope].items(), strict=True):
            ascending = group[::-1]
            scores = [left, *(p["threshold"] for p in ascending), right]
            values = [ascending[0]["f1"], *(p["f1"] for p in ascending), 0]
            best = audits[scope][name]["max_f1_point"]
            ax.step(scores, values, where="pre", color="#176d85", linewidth=1.45)
            ax.axhline(floor, color="#a02635", linestyle="--", linewidth=1)
            ax.scatter(best["threshold"], best["f1"], color="#e18735", s=25, zorder=3)
            ax.set_title(f"{name}  |  peak {best['f1']:.1%}", fontsize=10)
            ax.grid(alpha=.18)
            rows.extend(dict(scope=scope, category=name, **point) for point in ascending)
        axes[0, 0].set(xlim=(left, right), ylim=(0, 1))
        axes[0, 0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=1))
        fig.suptitle(f"MCDD Validation | {label}", fontsize=17)
        fig.supxlabel("Anomaly score threshold  ·  predict anomaly when score ≥ threshold")
        fig.supylabel("Micro F1 (anomaly class)")
        fig.text(.5, .91, f"Dashed line: {floor:.0%} target  ·  Orange dot: maximum F1",
                 ha="center", color="#45525b")
        fig.tight_layout(rect=(.02, .04, 1, .89))
        fig.savefig(output / f"validation_threshold_f1_{scope}.png", dpi=180)
        plt.close(fig)
    write_csv(output / "validation_threshold_f1_curves.csv", rows)


def evaluate_rows(rows, thresholds):
    from mv_analysis.experiments.anomaly import binary_metrics

    grouped = defaultdict(list)
    for row in rows:
        threshold = thresholds[row["category"]]
        label, score = row["label"], row["score"]
        row["threshold"] = threshold
        row["margin"] = score - threshold
        row["prediction"] = int(score >= threshold)
        row["result"] = ("TP" if label else "FP") if row["prediction"] else ("FN" if label else "TN")
        grouped[row["category"]].append(row)
    summary = {name: binary_metrics([r["label"] for r in group], [r["score"] for r in group], thresholds[name])
               for name, group in sorted(grouped.items())}
    totals = Counter(row["result"] for row in rows)
    tp, fp, fn = (totals[k] for k in ("TP", "FP", "FN"))
    return {"counts": dict(totals), "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
            "f1": 2 * tp / max(2 * tp + fp + fn, 1),
            "macro_f1": float(np.mean([row["f1"] for row in summary.values()])),
            "ranking": binary_metrics([r["label"] for r in rows], [r["score"] for r in rows]),
            "by_category": summary}


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No records for {path.name}")
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def image_row(record, score):
    return dict(image_id=record.image_id, category=record.item, product_id=record.product_id,
                view=record.view, label=record.image_label, product_label=record.product_label, score=score)


def render(record, heat, mask, destination, threshold):
    with Image.open(record.image_path) as source:
        raw = source.convert("RGB")
    raw.thumbnail((340, 340))
    rgb = np.asarray(raw)
    small = cv2.resize(heat, raw.size)
    strength = np.clip(small / max(threshold * 1.5, 1e-8), 0, 1)
    colored = cv2.applyColorMap(np.uint8(255 * strength), cv2.COLORMAP_TURBO)[..., ::-1]
    overlay = np.ascontiguousarray((0.64 * rgb + 0.36 * colored).astype(np.uint8))
    for field, level, color in [(small, threshold, (255, 65, 65))]:
        regions, _ = cv2.findContours((field >= level).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, regions, -1, color, 1)
    if mask is not None and mask.any():
        points, _ = cv2.findContours(cv2.resize(mask.astype(np.uint8), raw.size,
                                  interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, points, -1, (70, 245, 140), 2)
    panel = Image.new("RGB", (raw.width * 2, raw.height))
    panel.paste(raw, (0, 0))
    panel.paste(Image.fromarray(overlay), (raw.width, 0))
    panel.save(destination, quality=84)


def make_gallery(output, selected):
    for kind, name in (("FN", "false_negatives"), ("FP", "false_positives")):
        folder = output / name
        rows = [r for r in selected if r["result"] == kind]
        page_count = (len(rows) + 71) // 72
        links = " · ".join(f'<a href="page_{n:03}.html">{n}</a>' for n in range(1, page_count + 1))
        header = ('<!doctype html><meta charset="utf-8"><title>MCDD 진단 갤러리</title>'
                  '<style>body{font:16px system-ui;margin:24px}main{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:16px}figure{margin:0}img{width:100%}</style>')
        (folder / "index.html").write_text(
            header + f"<h1>{name} · {len(rows):,}장</h1><p>{links}</p>"
            "<p>왼쪽 원본, 오른쪽 이상 맵. 녹색은 실제 결함 마스크, 빨간색은 Validation 픽셀 임계값의 예측 경계입니다. "
            "이미지 판정은 별도의 품목별 임계값을 사용합니다.</p>", encoding="utf-8")
        for i in range(page_count):
            cards = []
            for row in rows[i * 72:(i + 1) * 72]:
                f = row["image_id"] + ".jpg"
                title = escape(f"{row['category']} · {row['view']} · {row['image_id']} · score {row['score']:.5f} / threshold {row['threshold']:.5f} · {row['clue']}")
                cards.append(f'<figure><a href="overlays/{f}"><img loading="lazy" src="overlays/{f}"></a><figcaption>{title}</figcaption></figure>')
            (folder / f"page_{i+1:03}.html").write_text(header + f'<p><a href="index.html">목록</a> · {links}</p><main>' +
                                                         "".join(cards) + "</main>", encoding="utf-8")


def chart(output, result):
    names = list(result["image"]["by_category"])
    pos = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10, 5.8))
    ax.barh(pos - .18, [result["image"]["by_category"][n]["f1"] for n in names], height=.34,
            label="View F1", color="#176d85")
    ax.barh(pos + .18, [result["product"]["by_category"][n]["f1"] for n in names], height=.34,
            label="Product F1 (Max C1–C5)", color="#e7974c")
    ax.set(yticks=pos, yticklabels=names, xlim=(0, 1), xlabel="Test F1", title="MCDD | recall-first Validation thresholds")
    ax.invert_yaxis()
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=.2)
    fig.tight_layout()
    fig.savefig(output / "mcdd_category_f1.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 6))
    for name, item in result["image"]["by_category"].items():
        if item["pr"]:
            line, = ax.plot(item["pr"]["recall"], item["pr"]["precision"], label=name, lw=1.3)
            ax.scatter(item["recall"], item["precision"], s=26, color=line.get_color())
    ax.set(xlim=(0, 1.02), ylim=(0, 1.04), xlabel="Recall", ylabel="Precision",
           title="MCDD Test | View-level precision–recall and operating points")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(output / "mcdd_precision_recall.png", dpi=180)
    plt.close(fig)


def speed_check(model, dataset, device, checkpoint):
    from mv_analysis.experiments.benchmark import benchmark

    source = dataset.adapter.source
    indices = np.linspace(0, len(source.records) - 1, 50, dtype=int).tolist()
    record = geometry = None

    def prep(i):
        nonlocal record, geometry
        record = source.records[i]
        with Image.open(record.image_path) as image:
            pixels, _, _, geometry = prepare(image.convert("RGB"), None, np.empty((0, 4), dtype=np.float32),
                                             record, source.manifest.config)
        return dataset.adapter.image({"image": pixels}).unsqueeze(0).to(device)

    def post(outputs):
        from mv_analysis.experiments.bridge import restore_anomaly_prediction

        score_map = model.score_maps(outputs, (448, 448))[0].cpu().numpy()
        sample, score = restore_inputs(score_map, record, geometry)
        return restore_anomaly_prediction(sample, score=score, score_map=score_map)

    return benchmark(model, indices, input_ids=[source.records[i].image_id for i in indices],
                     device=device, batch_size=1, warmup=10, repetitions=len(indices),
                     preprocess=prep, postprocess=post, checkpoint=checkpoint)


def test_loop(model, test, device, thresholds, pixel_policy, output, rt_rows, storage):
    from mv_analysis.experiments.anomaly import pixel_inputs
    from mv_analysis.experiments.bridge import restore_anomaly_prediction
    from mv_analysis.experiments.contracts import PROTOCOL
    from mv_analysis.experiments.pixels import PixelAccumulator
    from mv_analysis.experiments.training_storage import require_training_space

    accum = PixelAccumulator(pixel_policy["pixel_score_range"], pixel_policy["pixel"])
    pixel_threshold = pixel_policy["pixel"]
    rows, errs, exclusions = [], [], []
    fusion = defaultdict(Counter)
    for name in ("false_negatives", "false_positives"):
        (output / name / "overlays").mkdir(parents=True)
    for i, (score_map, record, geometry) in enumerate(score_batches(model, test, device), 1):
        if i % 250 == 0:
            require_training_space(output, storage, "Test maps and error previews")
            print(f"Test {i}/{len(test.dataset)}", flush=True)
        sample, score = restore_inputs(score_map, record, geometry)
        raw = image_row(record, score)
        rows.append(raw)
        prediction = restore_anomaly_prediction(sample, score=score, score_map=score_map)
        heat = prediction["score_map"]
        h, w = heat.shape
        gt = dict(original_hw=(h, w), status="NG" if record.image_label else "OK", mask_status="MISSING", mask=None)
        if record.mask_path is not None:
            stat = record.mask_path.stat()
            gt.update(mask_status="PRESENT_POSITIVE" if record.image_label else "PRESENT_EMPTY",
                      mask={"original_mask_path": str(record.mask_path), "source_fingerprint": f"{stat.st_size}:{stat.st_mtime_ns}"})
        item, reason = pixel_inputs(gt, prediction)
        if item is not None:
            accum.update(*item)
        else:
            exclusions.append({"image_id": record.image_id, "reason": reason})
        threshold = thresholds[record.item]
        alert = score >= threshold
        py, px = np.unravel_index(heat.argmax(), heat.shape)
        mask = item[0] if item is not None else None
        if record.image_id in rt_rows:
            values = fusion[record.item]
            values["rt_missed_views"] += 1
            values["mcdd_alerted_views"] += int(alert)
            found = any(box[0] <= px < box[2] and box[1] <= py < box[3] for box in rt_rows[record.image_id])
            values["alerted_where_peak_inside_missed_box"] += int(alert and found)
        if alert == bool(record.image_label):
            continue
        kind = "false_positives" if alert else "false_negatives"
        peak_on_mask = bool(mask[py, px]) if record.image_label and mask is not None else None
        mask_max = float(heat[mask].max()) if mask is not None and mask.any() else None
        if record.image_label:
            clue = "peak_on_gt_mask" if peak_on_mask else "peak_outside_gt_mask" if peak_on_mask is False else "mask_unavailable"
        else:
            clue = ("peak_within_5pct_frame_edge" if min(px, py, w - 1 - px, h - 1 - py) < .05 * min(w, h)
                    else "peak_in_frame_interior")
        out = Path(kind) / "overlays" / f"{record.image_id}.jpg"
        render(record, heat, mask, output / out, pixel_threshold)
        errs.append(dict(raw, result="FP" if alert else "FN", threshold=threshold, margin=score-threshold,
                         peak_x=int(px), peak_y=int(py), peak_on_mask=peak_on_mask,
                         max_in_gt_mask=mask_max, clue=clue, overlay=out.as_posix()))
    compatibility = nullcontext() if hasattr(np, "trapezoid") else patch.object(np, "trapezoid", np.trapz, create=True)
    with compatibility:
        pixel, aupro = accum.result(PROTOCOL["aupro_fpr_limit"], PROTOCOL["aupro_thresholds"])
    return rows, errs, {"pixel": pixel, "aupro": aupro, "exclusions": exclusions, "fusion": dict(fusion)}


def report(output, metrics, speed, errors, best, validation, rt_scope):
    image = metrics["image"]
    product = metrics["product"]
    def brief(value):
        c = value["counts"]
        return (f"리콜 **{value['recall']:.2%}**, 정밀도 **{value['precision']:.2%}**, "
                f"Micro F1 **{value['f1']:.2%}**, Macro F1 **{value['macro_f1']:.2%}**, "
                f"미탐 **{c.get('FN', 0):,}건**, 오탐 **{c.get('FP', 0):,}건**")
    lines = [
        "# MCDD 독립 구현 Real-IAD Test 요약", "",
        f"50에포크 학습과 Validation 완료. 최고 Validation 이미지 AUROC 체크포인트는 {best['epoch']+1}번째 "
        f"에포크(`{Path(best['path']).name}`)이며 Validation 이미지 AUROC는 **{best['score']:.2%}**다.", "",
        "## 평가 기준과 결과", "",
        metrics.get("threshold_rule", "10품목마다 Validation에서 최대 리콜을 유지하는 가장 높은 임계값을 선택했다.") + " "
        "시점별 점수와 C1–C5 Max 제품 점수에 대해 임계값을 각각 보정했다. Test에서 임계값을 변경하지 않았다. "
        "클래스 F1은 품목 내 정상·이상 구분을 뜻한다.", "",
        f"- Validation 시점 및 제품 전체 리콜 {validation['image']['recall']:.2%} / {validation['product']['recall']:.2%}.",
        f"- Test 이미지 {image['ranking']['n']:,}장 — {brief(image)}.",
        f"- Test 제품 {product['ranking']['n']:,}개 — {brief(product)}.",
        f"- Test 순위 이미지 AUROC **{image['ranking']['auroc']:.2%}**, 제품 AUROC **{product['ranking']['auroc']:.2%}**.",
        f"- 원본 픽셀 AUROC **{metrics['pixel']['auroc']:.2%}**, AP **{metrics['pixel']['ap']:.2%}**, "
        f"F1 **{metrics['pixel']['f1']:.2%}**, AUPRO **{metrics['aupro']['value']:.2%}**. "
        f"패딩을 제외하고 최고 체크포인트의 Validation 픽셀 구간·임계값을 적용했다. 픽셀 평가 제외 {len(metrics['exclusions'])}장.", "",
        "| 품목 | 시점 리콜 | 시점 정밀도 | 시점 F1 | 제품 리콜 | 제품 F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, i in image["by_category"].items():
        pr = product["by_category"][name]
        lines.append(f"| {name} | {i['recall']:.2%} | {i['precision']:.2%} | {i['f1']:.2%} | {pr['recall']:.2%} | {pr['f1']:.2%} |")
    lines.extend(["", "## 추론 속도", "",
                  f"RTX 3070, FP32, 배치 1, 448×448, Test 표본 {speed['repetitions']}장, 워밍업 {speed['warmup']}회. "
                  "종단 시간은 원본 읽기, 전처리, forward, 점수 맵 계산과 원본 좌표 복원을 포함한다.", "",
                  "| 구간 | p50 ms | p95 ms | FPS |", "|---|---:|---:|---:|"])
    for key, label in (("model_only", "모델 forward"), ("end_to_end", "종단")):
        i = speed[key]
        lines.append(f"| {label} | {i['p50_ms']:.2f} | {i['p95_ms']:.2f} | {i['fps']:.2f} |")
    fn = [r for r in errors if r["result"] == "FN"]
    fp = [r for r in errors if r["result"] == "FP"]
    ftypes = Counter(r["clue"] for r in fn)
    ptypes = Counter(r["clue"] for r in fp)
    tops = lambda items: ", ".join(f"{key} {n}건" for key, n in Counter(r["category"] for r in items).most_common(3))
    lines.extend(["", "## 미탐·오탐 분석", "",
        f"- 미탐 상위 품목은 {tops(fn) or '없음'}이다. 미탐은 해당 품목의 이미지 임계값 미달로 판정됐다. "
        f"최대점이 결함 마스크 밖인 사례 {ftypes['peak_outside_gt_mask']}건과 마스크 안인 사례 {ftypes['peak_on_gt_mask']}건을 구분했다. "
        f"마스크를 확인할 수 없는 사례는 {ftypes['mask_unavailable']}건이었다.",
        f"- 오탐 상위 품목은 {tops(fp) or '없음'}이다. 정상 시점에서 품목 임계값을 넘은 사례이며, "
        f"최대점이 원본 프레임 가장자리 5% 안에 위치한 사례 {ptypes['peak_within_5pct_frame_edge']}건, "
        f"그 외 {ptypes['peak_in_frame_interior']}건이었다. 이 분류는 열점의 위치를 설명하며 물리적 원인을 확정하지 않는다.",
        f"- 정상 시점 오탐 중 제품 자체는 NG인 경우가 {sum(r['product_label'] for r in fp):,}건이었다. 시점 지표와 제품 지표의 정답 단위가 다르므로 분리해 해석한다.",
        "", "## 세 모델 퓨전의 관점", ""])
    fusion = Counter()
    for group in metrics["fusion"].values():
        fusion.update(group)
    if fusion:
        lines.append(f"RT-DETRv2-S의 {rt_scope} 불량 미검 시점 {fusion['rt_missed_views']:,}장 중 "
                     f"MCDD는 {fusion['mcdd_alerted_views']:,}장을 경보했다. 경보와 함께 MCDD 최대점이 RT가 놓친 "
                     f"정답 박스 안에 들어간 시점은 {fusion['alerted_where_peak_inside_missed_box']:,}장이었다. "
                     "경보 일치는 이미지 선별의 보완 신호이며, 최대점 위치 일치도 박스 검출 성공이나 결함 코드 분류의 근거로 집계하지 않았다.")
    good = sorted(image["by_category"], key=lambda k: -image["by_category"][k]["f1"])[:3]
    poor = sorted(image["by_category"], key=lambda k: image["by_category"][k]["f1"])[:3]
    lines.extend([
        f"시점 F1 상위는 {', '.join(good)}, 하위는 {', '.join(poor)}다. MCDD의 강점은 검출기가 낸 박스 후보와 독립적인 이상 위치 신호를 제공하는 것이다. "
        "클래스 구분은 검출기가 맡아야 한다. 최대 리콜 설정의 오경보를 고려하면, MCDD를 무조건 OR 결합하기보다 "
        "검출기의 낮은 점수 후보를 같은 위치에서 확인하는 보조 신호로 Validation에서 먼저 검증한다.",
        "이 Test 교차 분석은 퓨전 가설을 만드는 용도다. 세 모델과 결합 규칙은 공통 Validation에서 결정하고 새 홀드아웃에서 확인한다.",
        "", "## 공유용 그래프", "",
        "- [품목별 시점·제품 F1](mcdd_category_f1.png)",
        "- [품목별 시점 정밀도–리콜과 선택점](mcdd_precision_recall.png)",
    ])
    text = "\n".join(lines) + "\n"
    (output / "report.md").write_text(text + "\n[로컬 오류 갤러리](error_index.html) · [미탐·오탐 목록](error_list.csv) · [제품 오류 목록](product_errors.csv)\n", encoding="utf-8")
    submit = output / "submission"
    submit.mkdir()
    (submit / "report.md").write_text(text, encoding="utf-8")
    for name in ("mcdd_category_f1.png", "mcdd_precision_recall.png"):
        (submit / name).write_bytes((output / name).read_bytes())


def run_qualified_test(args, data, model, device, views, products, storage, atomic_json):
    from mv_analysis.experiments.training_storage import require_training_space

    require_training_space(args.output, storage, "final Test for eligible categories")
    loader = evaluation_loader(data, "test", 0)
    rows = []
    for raw, record, geometry in score_batches(model, loader, device):
        if record.item in views or record.item in products:
            rows.append(image_row(record, restore_inputs(raw, record, geometry)[1]))
    by_scope = {"image": [r for r in rows if r["category"] in views],
                "product": [r for r in group_products(rows) if r["category"] in products]}
    result = {}
    for scope, thresholds in (("image", views), ("product", products)):
        if thresholds:
            result[scope] = evaluate_rows(by_scope[scope], thresholds)
            write_csv(args.output / f"qualified_test_{scope}.csv", by_scope[scope])
    atomic_json(args.output / "qualified_test_metrics.json", result)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--data-config", type=Path, default=ROOT / "project/configs/data.47.example.json")
    ap.add_argument("--mv-root", type=Path, default=ROOT.parent / "MV")
    ap.add_argument("--rt-errors", type=Path)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--val-f1-floor", type=float)
    ap.add_argument("--validation-curves", action="store_true", help="Write Validation curves and skip Test")
    a = ap.parse_args()
    if a.val_f1_floor is not None and not 0 < a.val_f1_floor <= 1:
        ap.error("--val-f1-floor must be in (0, 1]")
    if a.validation_curves and a.val_f1_floor is None:
        ap.error("--validation-curves requires --val-f1-floor")
    sys.path.insert(0, str(a.mv_root.resolve()))
    from mv_analysis.experiments.contracts import ThresholdPolicy, atomic_json, digest, file_sha256
    from mv_analysis.experiments.training_storage import require_training_space

    cv2.setNumThreads(1)
    storage = {"minimum_free_disk_gib": 20}
    require_training_space(a.output, storage, "startup")
    state = json.loads((a.run / "run.json").read_text())
    conf = json.loads((a.run / "config.json").read_text())
    if state["status"] != "COMPLETED" or file_sha256(a.run / "config.json") != state["config_sha256"]:
        raise ValueError("Expected a complete and verifiable training run")
    best = json.loads((a.run / f"selection_{conf['epochs']-1:04d}.json").read_text())
    checkpoint = a.run / Path(best["checkpoint"]["path"]).name
    sha = file_sha256(checkpoint)
    if sha != best["checkpoint"]["sha256"]:
        raise ValueError("Best checkpoint checksum does not match")
    val_art = json.loads((a.run / f"validation_{best['checkpoint']['epoch']:04d}.json").read_text())
    pixel_policy = val_art["threshold_policy"]
    if val_art["checkpoint_sha256"] != sha or pixel_policy["validation_ids_sha256"] != conf["evaluation_ids_sha256"]["validation"]:
        raise ValueError("Pixel policy does not belong to this checkpoint and Validation cohort")
    frozen = ThresholdPolicy(**pixel_policy).validate("REAL")
    data = selected_manifest(a.data_config, a.data_root)
    if data.digest != conf["manifest_sha256"]:
        raise ValueError("Manifest differs from the training run")
    for split, name in (("val", "validation"), ("test", "test")):
        if digest(sorted(r.image_id for r in data.select(split))) != conf["evaluation_ids_sha256"][name]:
            raise ValueError(f"Unexpected {name} IDs")
    if set(frozen.validation_product_hashes) & {digest("/".join(r.product_key)) for r in data.select("test")}:
        raise ValueError("Validation and Test product groups overlap")
    a.output.mkdir(parents=True, exist_ok=False)
    device = torch.device(a.device)
    info = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = MCDD(**info["model_parameters"])
    model.load_state_dict(info["model"])
    del info
    model = model.to(device).eval()
    val = evaluation_loader(data, "val", 0)
    require_training_space(a.output, storage, "Validation threshold selection")
    val_rows = []
    print(f"Using best epoch {best['checkpoint']['epoch']+1}; scoring Validation", flush=True)
    for i, (raw, rec, geo) in enumerate(score_batches(model, val, device), 1):
        val_rows.append(image_row(rec, restore_inputs(raw, rec, geo)[1]))
        if i % 500 == 0:
            print(f"Validation {i}/{len(val.dataset)}", flush=True)
    val_products = list(group_products(val_rows))
    floor = a.val_f1_floor
    rule = "highest score attaining maximum Validation recall per category"
    if floor is None:
        tv, tp = calibrate(val_rows), calibrate(val_products)
    else:
        curves = {"image": {}, "product": {}} if a.validation_curves else None
        audits = {scope: floor_candidates(rows, floor, curves=curves[scope] if curves is not None else None)
                  for scope, rows in (("image", val_rows), ("product", val_products))}
        write_floor_audit(a.output, audits, floor, sha, conf["evaluation_ids_sha256"]["validation"], atomic_json)
        if curves is not None:
            write_threshold_curves(a.output, curves, audits, floor)
            return
        rule = f"maximum Validation recall with per-category F1 >= {floor:.2%}; ties by F1 then threshold"
        tv, tp = ({name: entry["selected"]["threshold"] for name, entry in scopes.items()
                   if entry["selected"] is not None} for scopes in audits.values())
        if len(tp) < len(audits["product"]) or len(tv) < len(audits["image"]):
            atomic_json(a.output / "thresholds.json", {
                "rule": rule, "checkpoint_sha256": sha, "source_split": "validation",
                "status": "infeasible_for_complete_test", "view": tv, "product": tp,
            })
            print(f"Validation F1 floor: {len(tv)} qualifying view categories and {len(tp)} product categories. "
                  "Complete Test skipped. See validation_floor.csv.", flush=True)
            if not tv and not tp:
                return
            run_qualified_test(a, data, model, device, tv, tp, storage, atomic_json)
            return
    validation = {"image": evaluate_rows(val_rows, tv), "product": evaluate_rows(val_products, tp)}
    atomic_json(a.output / "thresholds.json", {
        "rule": rule, "checkpoint_sha256": sha, "source_split": "validation", "view": tv, "product": tp, "pixel": pixel_policy,
    })
    rt_rows = defaultdict(list)
    if a.rt_errors:
        with a.rt_errors.open(encoding="utf-8-sig", newline="") as s:
            for row in csv.DictReader(s):
                if row["error_type"] == "FN" and int(row["class_id"]) < 37:
                    rt_rows[row["image_id"]].append(tuple(float(row[k]) for k in ("x0", "y0", "x1", "y1")))
    test = evaluation_loader(data, "test", 0)
    require_training_space(a.output, storage, "final Test")
    print("Thresholds frozen. Scoring Test and collecting pixel/error evidence", flush=True)
    views, errors, result = test_loop(model, test, device, tv, pixel_policy, a.output, rt_rows, storage)
    products = list(group_products(views))
    result.update(image=evaluate_rows(views, tv), product=evaluate_rows(products, tp),
                  threshold_rule=rule, checkpoint_sha256=sha, best_validation_epoch=best["checkpoint"]["epoch"] + 1)
    assert len(errors) == result["image"]["counts"].get("FN", 0) + result["image"]["counts"].get("FP", 0)
    assert len(views) == len(test.dataset) and len(products) * 5 == len(views)
    atomic_json(a.output / "metrics.json", result)
    write_csv(a.output / "image_scores.csv", views)
    write_csv(a.output / "error_list.csv", errors)
    write_csv(a.output / "product_errors.csv", [r for r in products if r["result"] in {"FN", "FP"}])
    class_rows = []
    for name, m in result["image"]["by_category"].items():
        pm = result["product"]["by_category"][name]
        class_rows.append(dict(category=name, image_threshold=tv[name], product_threshold=tp[name],
                               **{f"image_{k}": m[k] for k in ("n", "tp", "fp", "fn", "precision", "recall", "f1", "auroc", "ap")},
                               **{f"product_{k}": pm[k] for k in ("n", "tp", "fp", "fn", "precision", "recall", "f1", "auroc", "ap")}))
    write_csv(a.output / "class_metrics.csv", class_rows)
    make_gallery(a.output, errors)
    (a.output / "error_index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>MCDD 오류 검토</title><h1>MCDD Test 오류</h1>'
        '<ul><li><a href="false_negatives/index.html">미탐 갤러리</a></li>'
        '<li><a href="false_positives/index.html">오탐 갤러리</a></li>'
        '<li><a href="error_list.csv">시점 오류 목록</a></li><li><a href="product_errors.csv">제품 오류 목록</a></li></ul>',
        encoding="utf-8")
    print("Test metrics complete. Measuring speed", flush=True)
    speed = speed_check(model, test.dataset, device, checkpoint)
    atomic_json(a.output / "speed.json", speed)
    chart(a.output, result)
    report(a.output, result, speed, errors, dict(best["checkpoint"], score=best["score"]),
           validation, "전체 Micro F1 70% 하한 실험")
    print(a.output / "report.md", flush=True)


if __name__ == "__main__":
    main()
