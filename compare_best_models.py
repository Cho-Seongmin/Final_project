import os
import tempfile
import yaml
import pandas as pd
from ultralytics import YOLO

# =====================================================================
# 1. 비교할 모델 목록 및 테스트할 신뢰도 임계값(conf) 설정
# =====================================================================
CANDIDATE_MODELS = {
    "YOLOv26s (기존)": "best_26s.pt",
    "YOLOv26s_today (best)": "best.pt",
    "YOLOv26s_today (last)": "last.pt",
}

# 모델별로 최적 conf 지점이 다를 수 있으므로 주요 구간을 함께 비교
CONF_THRESHOLDS = [0.49, 0.55, 0.62]

ORIGINAL_YAML_PATH = "datasets/drinks_dataset/data.yaml"


def prepare_local_yaml(original_yaml: str, temp_yaml: str) -> str:
    """현재 맥북의 절대 경로로 맞춘 임시 평가용 yaml 파일을 생성합니다."""
    if not os.path.exists(original_yaml):
        raise FileNotFoundError(f"데이터셋 설정 파일을 찾을 수 없습니다: {original_yaml}")

    with open(original_yaml, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    dataset_abs_dir = os.path.abspath(os.path.dirname(original_yaml))
    data["path"] = dataset_abs_dir
    data["train"] = "train/images"
    data["val"] = "valid/images"
    data["test"] = "test/images"

    with open(temp_yaml, "w", encoding="utf-8") as f:
        yaml.dump(data, f, allow_unicode=True)

    return temp_yaml


def evaluate_models():
    """등록된 후보 모델들을 여러 conf 기준 및 클래스별로 평가해 비교표를 출력합니다."""
    eval_results = []
    class_results = []
    project_dir = os.path.dirname(os.path.abspath(__file__))
    temp_yaml_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".yaml",
            prefix="_temp_eval_data_",
            dir=project_dir,
            delete=False,
        ) as temp_file:
            temp_yaml_path = temp_file.name

        original_yaml_path = os.path.join(project_dir, ORIGINAL_YAML_PATH)
        yaml_to_use = prepare_local_yaml(original_yaml_path, temp_yaml_path)

        for model_name, rel_weight_path in CANDIDATE_MODELS.items():
            weight_path = os.path.join(project_dir, rel_weight_path)
            if not os.path.exists(weight_path):
                print(f"⚠️ 건너뜀: '{rel_weight_path}' 파일이 폴더에 없습니다.")
                continue

            model = YOLO(weight_path)
            names = model.names

            for conf_th in CONF_THRESHOLDS:
                print(f"🔍 [{model_name}] (conf={conf_th}) 테스트 데이터셋 평가 중...")
                try:
                    metrics = model.val(
                        data=yaml_to_use,
                        split="test",
                        conf=conf_th,
                        device="cpu",
                        verbose=False,
                    )

                    precision = float(metrics.box.mp)
                    recall = float(metrics.box.mr)
                    f1_score = (2 * precision * recall) / (precision + recall + 1e-9)
                    map50 = float(metrics.box.map50)
                    map50_95 = float(metrics.box.map)
                    inference_ms = float(metrics.speed["inference"])

                    eval_results.append({
                        "모델명": model_name,
                        "파일": rel_weight_path,
                        "conf": conf_th,
                        "mAP50-95(종합)": round(map50_95, 4),
                        "mAP50": round(map50, 4),
                        "F1-Score": round(f1_score, 4),
                        "Precision": round(precision, 4),
                        "Recall": round(recall, 4),
                        "속도(ms)": round(inference_ms, 1),
                    })

                    # 기본 기준(conf=0.62)일 때 클래스별 세부 점수도 기록
                    if conf_th == 0.62:
                        row_cls = {"모델명": model_name, "파일": rel_weight_path}
                        for idx, ap50 in enumerate(metrics.box.ap50):
                            cls_label = names.get(idx, f"class_{idx}")
                            row_cls[f"{cls_label}_AP50"] = round(float(ap50), 4)
                        class_results.append(row_cls)

                except Exception as model_err:
                    print(f"❌ [{model_name}] (conf={conf_th}) 평가 오류: {model_err}")

        if eval_results:
            df = pd.DataFrame(eval_results)
            df = df.sort_values(
                by=["F1-Score", "mAP50-95(종합)"], ascending=False
            ).reset_index(drop=True)
            df.index = df.index + 1

            print("\n" + "=" * 95)
            print("🏆 모델 및 신뢰도(conf)별 종합 성능 비교 순위표 (기준: test 데이터셋)")
            print("=" * 95)
            print(df.to_string())
            print("=" * 95)

            if class_results:
                df_cls = pd.DataFrame(class_results)
                df_cls.index = df_cls.index + 1
                print("\n📊 클래스별 세부 정확도 비교 (conf=0.62 기준)")
                print("-" * 75)
                print(df_cls.to_string())
                print("-" * 75)
        else:
            print("\n평가할 수 있는 모델 파일이 없습니다. CANDIDATE_MODELS의 파일 경로를 확인해 주세요.")

    except Exception as e:
        print(f"🚨 전체 평가 실행 오류: {e}")

    finally:
        if temp_yaml_path and os.path.exists(temp_yaml_path):
            os.remove(temp_yaml_path)


if __name__ == "__main__":
    evaluate_models()
