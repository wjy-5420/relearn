"""Evaluate validation or test data and write a Markdown performance report."""

import numpy as np
import torch
from report_metrics import PixelMetrics, anomaly_breakdown, operating_point

from relearn.adapters import build_loader
from relearn.data import Manifest


def anomaly_view_maps(name, model, batch, device):
    if name == "hvq_trans":
        outputs = model({"image": batch["image"].to(device), "clslabel": batch["clslabel"]})
        return outputs["pred"], outputs["loss"].mean()
    from utils import cal_anomaly_maps

    images = batch[0].to(device)
    encoded, decoded = model(images)
    maps, _ = cal_anomaly_maps(encoded, decoded, images.shape[-1])
    loss = torch.stack([1 - torch.nn.functional.cosine_similarity(a.flatten(1), b.flatten(1)).mean()
                        for a, b in zip(encoded, decoded, strict=True)]).mean()
    return maps, loss


def anomaly_metrics(name, model, loader, device, thresholds, validation, detailed):
    image_scores = []
    loss_total = 0.0
    pixel = PixelMetrics() if detailed else None
    for batch in loader:
        maps, loss = anomaly_view_maps(name, model, batch, device)
        loss_total += float(loss) * len(maps)
        if pixel is not None:
            masks = batch["mask"] if name == "hvq_trans" else batch[1]
            pixel.update(maps.cpu().numpy(), masks.numpy())
        pixels = maps.flatten(1)
        scores = pixels.topk(max(1, pixels.shape[1] // 100), dim=1).values.mean(1)
        image_scores.extend(scores.cpu().tolist())

    result = anomaly_breakdown(loader.dataset.source.records, image_scores, thresholds, validation)
    result["eval loss"] = loss_total / len(image_scores)
    if pixel is not None:
        result["pixel"] = pixel.result(thresholds.get("pixel"), validation)
        if "threshold_bin" in result["pixel"]:
            result["thresholds"]["pixel"] = result["pixel"]["threshold_bin"]
    return result


def detection_metrics(model, loader, device, output, thresholds, validation, detailed):
    from detection_report import evaluate_detection

    classes = loader.dataset.source.classes.classes
    return evaluate_detection(model, loader, device, output, classes, thresholds, validation, detailed)


@torch.inference_mode()
def evaluate_split(name, model, manifest, device, output, settings, split, *, detailed=True, thresholds=None):
    if split not in ("val", "test"):
        raise ValueError(f"지원하지 않는 평가 분할: {split}")
    model.eval()
    detection = name == "yolo11s"
    if detection:
        # Diagnostic evaluation permits weak annotations without changing the on-disk config.
        config = manifest.config | {"diagnostic_unverified_detection_targets": True}
        manifest = Manifest(manifest.records, config, manifest.digest)
    print(f"{name}: {split} 성능 평가 중", flush=True)
    loader = build_loader(name, manifest, split, batch_size=settings["batch_size"],
                          workers=settings["workers"])
    if detection:
        return detection_metrics(model, loader, device, output, thresholds or {}, split == "val", detailed)
    return anomaly_metrics(name, model, loader, device, thresholds or {}, split == "val", detailed)


def cell(value):
    if value is None:
        return "N/A"
    if isinstance(value, (float, np.floating)):
        return f"{value:.4f}"
    return str(value).replace("|", "\\|")


def table(headers, rows):
    return ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |",
            *("| " + " | ".join(map(cell, row)) + " |" for row in rows)]


def anomaly_section(metrics, figures, prefix, title):
    lines = [f"### {title}", ""]
    keys = ("count", "positives", "AUROC", "AP", "Recall at FPR ≤ 1%", "FPR at Recall ≥ 95%", "threshold")
    lines += table(("단위", *keys), ((level, *(metrics[level].get(k) for k in keys))
                                    for level in ("image", "product")))
    if figures:
        figures.bars(f"{prefix}-overview", f"{title} — AUROC and AP",
                     [(f"{level} {key}", metrics[level][key]) for level in ("image", "product")
                      for key in ("AUROC", "AP")])
    for level in ("image", "product"):
        row = metrics[level]
        if figures:
            figures.curves(f"{prefix}-{level}-curves", f"{level.title()} score curves", row.get("curves", {}))
        if "operating" in row:
            op = row["operating"]
            lines += ["", f"#### {level} 임계값 적용 결과", "", *table(("지표", "값"), op.items())]
            if figures:
                figures.matrix(f"{prefix}-{level}-confusion", f"{level.title()} classification",
                               np.array([[op["TN"], op["FP"]], [op["FN"], op["TP"]]]), ["Normal", "Defect"])
                figures.bars(f"{prefix}-{level}-operating", f"{level.title()} decision metrics",
                             [(k, v) for k, v in op.items() if k not in ("TP", "FP", "TN", "FN", "MCC")])
    for index, (group, rows) in enumerate(metrics["breakdown"].items()):
        lines += ["", f"#### {group}", "", *table(("그룹", "표본", "이상", "AUROC", "AP", "F1"),
                  ((name, row["count"], row["positives"], row["AUROC"], row["AP"], row.get("operating", {}).get("F1"))
                   for name, row in rows.items()))]
        average = []
        for key in ("AUROC", "AP", "F1"):
            values = [row.get(key, row.get("operating", {}).get(key)) for row in rows.values()]
            values = [v for v in values if v is not None]
            average.append(float(np.mean(values)) if values else None)
        lines += ["", f"그룹 단순 평균 AUROC {cell(average[0])}, AP {cell(average[1])}, F1 {cell(average[2])}"]
        if figures:
            figures.bars(f"{prefix}-groups-{index + 1}", ("By-item image AP", "By-view image AP",
                         "By-item product AP")[index], [(name, row["AP"]) for name, row in rows.items()])
    if "pixel" in metrics:
        pixel = metrics["pixel"]
        lines += ["", "#### 픽셀 위치 평가", "",
                  "448×448 마스크 기준입니다. AUROC·AP·AUPRO는 4,096구간 히스토그램으로 근사합니다. "
                  "AUPRO는 8방향 연결 영역의 평균 겹침을 FPR 0–0.30에서 정규화한 값입니다.", "",
                  *table(("지표", "값"), ((k, v) for k, v in pixel.items() if k not in ("curves", "PRO curve")))]
        if figures:
            curves = dict(pixel.get("curves", {}))
            if "PRO curve" in pixel:
                curves["PRO"] = pixel["PRO curve"]
            figures.curves(f"{prefix}-pixel-curves", "Pixel localization curves", curves)
            figures.bars(f"{prefix}-pixel-metrics", "Pixel localization metrics",
                         [(k, pixel.get(k)) for k in ("AUROC", "AP", "AUPRO@0.30", "F1 / Dice", "IoU")])
    if figures and metrics["errors"]:
        lines += ["", "#### 점수 차이가 큰 이미지 오분류 사례", "",
                  *table(("유형", "이미지 ID", "품목", "시점", "점수"), metrics["errors"])]
    return lines


def detection_section(metrics, figures):
    lines = []
    if metrics["unverified_target_images"]:
        lines += ["검증 대기 박스가 포함된 진단용 결과입니다. 독립 검증 성능으로 보고할 수 없습니다.", ""]
    keys = ("images", "objects", "unverified_target_images", "mAP50", "mAP75", "mAP50-95")
    lines += table(keys, [[metrics[k] for k in keys]])
    if "box operating" in metrics:
        lines += ["", "### 검출 판정 지표", "",
                  "Val의 평균 클래스 F1 곡선에서 고른 신뢰도와 IoU 0.50을 사용합니다. "
                  "혼동행렬은 위치로 먼저 매칭하고 다른 클래스로 예측한 경우를 별도로 셉니다.", "",
                  *table(("지표", "값"), [("confidence", metrics["thresholds"]["box"]),
                                                 *metrics["box operating"].items()])]
        if figures:
            figures.matrix("box-confusion", "Box confusion (class IDs, BG = background)",
                           metrics["confusion"], [str(row) for row in range(metrics["confusion"].shape[0] - 1)] + ["BG"])
            figures.histogram("matched-iou", "Correct-class matched boxes", metrics["overlaps"], "IoU")
    class_keys = ("id", "name", "objects", "AP50", "AP75", "AP50-95", "TP", "FP", "FN", "Precision", "Recall", "F1")
    lines += ["", "### 클래스별 검출 성능", "",
              *table(class_keys, ([row.get(k) for k in class_keys] for row in metrics["classes"]))]
    for title, key in (("정상·결함 그룹", "groups"), ("품목별", "item"), ("시점별", "view"),
                       ("결함 코드별 클래스 평균", "defect code")):
        if key in metrics:
            lines += ["", f"### {title}", "", *table(("그룹", "mAP50", "mAP75", "mAP50–95"),
                      ((label, row["mAP50"], row["mAP75"], row["mAP50-95"]) for label, row in metrics[key].items()))]
            if figures:
                labels = {"결함": "Defect", "정상": "Normal"}
                figures.bars(f"box-{key}", f"mAP50–95 by {key}",
                             [(labels.get(label, label), row["mAP50-95"]) for label, row in metrics[key].items()])
    for title, key in (("검증 대기 표시가 없는 이미지의 부분집합", "verified subset"), ("COCO 원본 픽셀 크기별 AP", "AP by size")):
        if key in metrics:
            lines += ["", f"### {title}", "", *table(("지표", "값"), metrics[key].items())]
    if figures:
        figures.curves("box-curves", "YOLO11s detection curves", metrics["curves"])
        figures.bars("box-overview", "YOLO11s average precision",
                     [(key, metrics[key]) for key in ("mAP50", "mAP75", "mAP50-95")])
        figures.bars("box-class-ap", "Per-class AP50–95", [(row["name"], row["AP50-95"]) for row in metrics["classes"]])
        if "AP by size" in metrics:
            figures.bars("box-size-ap", "COCO AP by object size", metrics["AP by size"].items())
    lines += ["", "이미지 점수는 결함 클래스로 검출한 박스의 최고 신뢰도입니다. "
              "검출이 없는 이미지는 0점, 제품 점수는 시점별 최고점입니다.", "",
              *anomaly_section(metrics["prediction"], figures, "yolo-anomaly", "Image and product anomaly scores")]
    return lines


def write_report(name, manifest, output, settings, epoch, train_losses, split, metrics, checkpoint="last.pt",
                 *, history=None):
    from report_figures import Figures

    title = "Validation" if split == "val" else "Test"
    figures = Figures(output, split)
    lines = [f"# {name} {title} 성능 보고서", "", f"- 체크포인트 `{checkpoint}` (에포크 {epoch})",
             f"- 실제 배치 {settings['batch_size']}", f"- 데이터 CSV SHA-256 `{manifest.digest}`", "",
             f"## {title} 성능", ""]
    if name == "yolo11s":
        lines += detection_section(metrics, figures)
    else:
        lines += ["이미지 점수는 이상 맵 상위 1% 픽셀의 평균, 제품 점수는 시점별 최고점입니다. "
                  "판정 지표는 Val에서 최대 F1 임계값을 선택하고 Test에 적용합니다.", "",
                  *anomaly_section(metrics, figures, "anomaly", "Image and product anomaly scores")]
    if "eval loss" in metrics:
        lines += ["", "### 평가 손실", "",
                  "선정 분할 전체를 사용합니다. 이상 탐지 Train의 정상 전용 손실과 표본 구성이 다릅니다.", "",
                  *table(("항목", "값"), [("Total", metrics["eval loss"]),
                                           *metrics.get("eval loss components", {}).items()])]

    lines += ["", "## 에포크별 학습 손실", "",
              *table(("에포크", "학습 손실"), enumerate(train_losses, 1))]
    if history:
        lines += ["", *history_section(history, settings, figures)]
    if figures:
        lines += ["", "## 지표 시각화", "",
                  "막대 끝 숫자는 지표 값입니다. 선 그래프의 가로축은 에포크 또는 판정 기준을, "
                  "혼동행렬의 행은 정답을, 열은 예측을 나타냅니다. 혼동행렬은 행별 비율로 색을 표시합니다.",
                  "", *[link + "\n" for link in figures.links]]
    path = output / ("report.md" if split == "val" else "test_report.md")
    temporary = path.with_suffix(".tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(path)
    print(f"성능 보고서: {path}", flush=True)


def history_section(history, settings, figures):
    telemetry = ["train seconds", "val seconds", "images/s", "peak train MiB", "peak val MiB",
                 "updates", "clipped", "mean grad norm", "max grad norm", "nonfinite", "lr"]
    losses = sorted({key for row in history for key in row.get("components", {})})
    validation = sorted({key for row in history for key in row.get("validation", {})})
    lines = ["## 실행 구성 및 학습 계측", "",
             *table(("항목", "값"), ((k, v) for k, v in settings.get("model_stats", {}).items())), "",
             f"누적 횟수 {settings.get('accumulate', 'N/A')}. NaN·Inf로 중단되면 `failure.md`에 위치가 기록됩니다.", "",
             *table(("Epoch", *telemetry), ([row["epoch"], *(row.get(k) for k in telemetry)] for row in history)), "",
             f"학습 누적 {sum(row.get('train seconds', 0) for row in history):.1f}초, "
             f"Validation 누적 {sum(row.get('val seconds', 0) for row in history):.1f}초, "
             f"최근 Validation 종료까지 총 {cell(history[-1].get('run seconds'))}초."]
    if losses:
        lines += ["", "### 모델별 평균 손실 항목", "", *table(("Epoch", *losses),
                  ([row["epoch"], *(row.get("components", {}).get(k) for k in losses)] for row in history))]
    if validation:
        lines += ["", "### 에포크별 Validation 추이", "", *table(("Epoch", *validation),
                  ([row["epoch"], *(row.get("validation", {}).get(k) for k in validation)] for row in history))]
    usage = history[-1].get("codebook usage", {})
    if usage:
        lines += ["", "### 마지막 에포크 품목별 코드북 사용률", "",
                  "품목의 5개 코드북에서 한 번 이상 선택된 슬롯의 비율입니다.", "",
                  *table(("품목", "사용률"), usage.items())]
        if figures:
            figures.bars("codebook-usage", "HVQ-Trans codebook utilization", usage.items())
    components = settings.get("dataset_stats", {})
    for index, (key, counts) in enumerate(components.items(), 1):
        if not counts:
            continue
        lines += ["", f"### {key}", "", *table(("그룹", "수"), counts.items())]
        if figures:
            figures.bars(f"data-{index}", key, counts.items(), bounded=False)
    if figures:
        def points(key, group=None):
            return [(r["epoch"], value) for r in history
                    if (value := (r.get(group, {}).get(key) if group else r.get(key))) is not None]

        figures.timeline("train-loss", "Mean training loss", {"Loss": points("loss")})
        model_stats = settings.get("model_stats", {})
        figures.bars("parameter-count", "Model parameter counts",
                     [(k, model_stats.get(k)) for k in ("Parameters", "Trainable parameters")], bounded=False)
        figures.timeline("time-history", "Time per epoch (seconds)",
                         {k: points(k) for k in ("train seconds", "val seconds")})
        for key, title in (("lr", "Learning rate"), ("images/s", "Training throughput (images/sec)"),
                           ("mean grad norm", "Mean gradient norm before clipping"),
                           ("clipped", "Clipped optimizer steps")):
            figures.timeline(key.replace("/", "-").replace(" ", "-"), title, {key: points(key)})
        if any(points(k) for k in ("peak train MiB", "peak val MiB")):
            figures.timeline("vram-history", "Peak allocated GPU memory (MiB)",
                             {k: points(k) for k in ("peak train MiB", "peak val MiB")})
        if losses:
            figures.timeline("loss-components", "Mean loss by component",
                             {k: points(k, "components") for k in losses})
        if usage:
            figures.timeline("codebook-history", "Codebook slot utilization by item",
                             {item: points(item, "codebook usage") for item in usage})
        if validation:
            figures.timeline("validation-history", "Validation metrics by epoch",
                             {k: points(k, "validation") for k in validation if k != "evaluation loss"})
            if points("evaluation loss", "validation"):
                figures.timeline("validation-loss", "Evaluation loss by epoch",
                                 {"Loss": points("evaluation loss", "validation")})
        batch_values = history[-1].get("batch samples", [])
        if batch_values:
            figures.timeline("batch-loss", "Last epoch: sampled batch loss",
                             {"Loss": batch_values}, xlabel="Batch")
    return lines
