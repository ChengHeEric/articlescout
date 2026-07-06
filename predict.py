import json
import math
import pickle
import random
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

from features import extract_all, FEATURE_ORDER


def _to_vector(feats):
    return [feats.get(k, 0) for k in FEATURE_ORDER]


FEATURE_NAMES = {
    "title_len": "标题长度",
    "title_word_count": "标题词数",
    "title_has_question": "标题含问号",
    "title_has_number": "标题含数字",
    "title_has_colon": "标题含冒号",
    "title_power_word_count": "标题权力词数",
    "title_sentiment": "标题情绪分",
    "title_starts_with_how": "标题以 How 开头",
    "title_starts_with_why": "标题以 Why 开头",
    "title_starts_with_number": "标题以数字开头",
    "content_len": "文章长度",
    "word_count": "总词数",
    "num_paragraphs": "段落数",
    "avg_paragraph_len": "平均段落长度",
    "num_sentences": "句子数",
    "avg_sentence_len": "平均句长",
    "flesch_reading_ease": "可读性 (Flesch)",
    "sentiment_mean": "平均情绪",
    "sentiment_std": "情绪波动",
    "pos_ratio": "正面句子比例",
    "neg_ratio": "负面句子比例",
    "first_para_len": "首段长度",
    "has_bullets": "含列表",
    "num_links": "链接数",
    "has_code": "含代码",
    "pronoun_ratio": "人称代词比例",
    "passive_ratio": "被动语态比例",
    "digit_density": "具体数据密度",
    "sensory_density": "感官词密度",
    "transition_density": "过渡词密度",
    "contrast_density": "对比词密度",
    "short_sentence_ratio": "短句比例",
    "long_sentence_ratio": "长句比例",
    "question_density": "问句密度",
    "exclamation_ratio": "感叹比例",
    "emphasis_score": "强调标记数",
    "anecdotal_open": "个人故事开头",
    "first_sent_short": "首句简洁",
    "first_has_contrast": "首句含对比",
}


def build_suggestions(feats, feature_importances=None):
    rules = []

    t = feats.get("title_word_count", 0)
    if t < 4:
        rules.append("标题太短（<4词），尝试使用『数字 + 名词 + 结果』结构")
    elif t > 14:
        rules.append("标题偏长（>14词），建议精简到 8-12 词")

    if not feats.get("title_has_number"):
        rules.append("标题不含数字，包含具体数字可提升点击率")
    if not feats.get("title_has_question"):
        rules.append("标题不是问句，反问/设问句式通常更吸引点击")
    if not feats.get("title_power_word_count"):
        rules.append("标题缺少权力词，尝试加入『essential』『proven』『ultimate』等")
    if feats.get("first_para_len", 0) > 60:
        rules.append(f"首段过长（{feats['first_para_len']}词），建议缩短到 20-40 词快速抓住读者")
    flesch = feats.get("flesch_reading_ease", 50)
    if flesch < 30:
        rules.append(f"可读性偏低（Flesch={flesch:.0f}），建议用更短句、更简单词汇")
    elif flesch > 70:
        pass
    if feats.get("pos_ratio", 0) < 0.1:
        rules.append("正面情绪句子过少，适当加入积极表达可提升分享意愿")
    if feats.get("sentiment_std", 0) < 0.2:
        rules.append("全文情绪波动小，加入情绪起伏能提高读者参与度")
    if not feats.get("has_bullets"):
        rules.append("没有列表/要点，要点式呈现可以提高可扫读性")
    if feats.get("num_links", 0) == 0:
        rules.append("没有外部链接，引用权威来源可增加可信度")
    if feats.get("pronoun_ratio", 0) < 0.01:
        rules.append("人称代词使用少，增加 you/we/our 能让文章更有对话感")

    if feats.get("passive_ratio", 0) > 0.05:
        rules.append(f"被动语态偏多（{feats['passive_ratio']:.1%}），多用主动语态让文章更有力")
    if feats.get("digit_density", 0) < 0.005:
        rules.append("具体数据太少，加入数字/统计数据提升可信度和说服力")
    if feats.get("sensory_density", 0) < 0.01:
        rules.append("感官描写不足，加入视觉/听觉/触觉细节让内容更生动")
    if feats.get("transition_density", 0) < 0.005:
        rules.append("过渡词使用少，加入 however/meanwhile/therefore 等提升行文流畅度")
    if feats.get("contrast_density", 0) < 0.005:
        rules.append("缺少对比手法，用『but』『however』设置转折能增加张力")
    if feats.get("short_sentence_ratio", 0) < 0.1:
        rules.append("几乎没有短句，穿插一些 3-8 词的短句能增强节奏感")
    if feats.get("long_sentence_ratio", 0) > 0.3:
        rules.append("长句偏多（>40词），拆分成更简洁的短句提高可读性")
    if feats.get("question_density", 0) < 0.01:
        rules.append("文中缺少问句，设问能吸引读者继续往下读")
    if feats.get("exclamation_ratio", 0) < 0.005:
        rules.append("缺少情感浓度，适当加入感叹句增强情绪表达")
    if not feats.get("anecdotal_open"):
        rules.append("不以个人故事/经历开头，叙事性开头更能建立连接")
    if feats.get("first_sent_short"):
        pass
    else:
        rules.append("首句不够简洁，第一句话最好控制在 12 词以内抓住注意力")

    if feature_importances:
        feats_with_imp = sorted(
            [(k, v) for k, v in feats.items() if k in feature_importances],
            key=lambda x: -feature_importances.get(x[0], 0),
        )[:3]
        for name, val in feats_with_imp:
            rules.append(f"重要特征「{FEATURE_NAMES.get(name, name)}」当前值={val:.2f}")

    return rules[:5]


def load_data(data_dir="data"):
    data_file = Path(data_dir) / "dataset.json"
    if not data_file.exists():
        return None
    with open(data_file) as f:
        return json.load(f)


def train(data_dir="data", model_dir="data"):
    stories = load_data(data_dir)
    if not stories:
        return None

    # Use log(score+1) as target — scores are power-law distributed
    X, y = [], []
    for s in stories:
        feats = extract_all(s["title"], s.get("article_text", ""))
        vec = _to_vector(feats)
        if all(v == 0 for v in vec):
            continue
        X.append(vec)
        y.append(math.log(s["score"] + 1))

    X = np.array(X)
    y = np.array(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=200, max_depth=12, random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"Model R² = {r2:.3f}, MAE = {mae:.3f} (log-score)")
    print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")

    importances = dict(zip(FEATURE_ORDER, model.feature_importances_))
    top_features = sorted(importances.items(), key=lambda x: -x[1])[:10]
    print("\nTop 10 features:")
    for name, imp in top_features:
        cn = FEATURE_NAMES.get(name, name)
        print(f"  {cn}: {imp:.3f}")

    model_path = Path(model_dir) / "model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump({"model": model, "feature_names": FEATURE_ORDER}, f)
    print(f"\nModel saved to {model_path}")
    return model


def predict(title, article_text=None, model_dir="data"):
    model_path = Path(model_dir) / "model.pkl"
    if not model_path.exists():
        return None, None, None

    with open(model_path, "rb") as f:
        data = pickle.load(f)
    model = data["model"]

    feats = extract_all(title, article_text or "")
    vec = np.array([_to_vector(feats)])
    log_pred = model.predict(vec)[0]
    score = math.exp(log_pred) - 1

    importances = dict(zip(FEATURE_ORDER, model.feature_importances_))
    suggestions = build_suggestions(feats, importances)

    percentile = None
    return score, feats, suggestions, percentile


def main():
    import sys
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python predict.py train              # 训练模型")
        print("  python predict.py score              # 交互式打分")
        print("  python predict.py score url <URL>    # 给 URL 打分")
        print("  python scan.py <n>                   # 扫描HN新文章并排名")
        print("  python serve.py <port>               # 启动 Web Dashboard")
        return

    cmd = sys.argv[1]

    if cmd == "train":
        train()

    elif cmd == "score":
        model_path = Path("data") / "model.pkl"
        if not model_path.exists():
            print("No trained model found. Run 'python -m articlescout.predict train' first.")
            return

        if len(sys.argv) > 2 and sys.argv[2] == "url":
            url = sys.argv[3]
            import requests as req
            import trafilatura
            html_text = ""
            text = ""
            try:
                resp = req.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
                if resp.ok:
                    html_text = resp.text
                    text = trafilatura.extract(html_text, include_formatting=False) or ""
            except Exception:
                downloaded = trafilatura.fetch_url(url)
                if downloaded:
                    text = trafilatura.extract(downloaded, include_formatting=False) or ""
                    html_text = downloaded
            title = ""
            if html_text:
                import re
                m = re.search(r'<title>(.*?)</title>', html_text, re.IGNORECASE | re.DOTALL)
                if m:
                    title = m.group(1).strip()
            if not title and text:
                lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
                title = lines[0][:120] if lines else ""
            score, feats, suggestions, _ = predict(title, text)
            print(f"\n=== 文章评分 ===")
            print(f"URL: {url}")
            print(f"Title: {title[:80]}")
            print(f"Predicted popularity: {score:.0f}")
            if suggestions:
                print(f"\n=== 建议 ===")
                for s in suggestions:
                    print(f"  • {s}")
        else:
            print("Paste your article title (or title + text, Ctrl+D to end):")
            lines = sys.stdin.read().strip().split("\n")
            title = lines[0]
            text = "\n".join(lines[1:])
            score, feats, suggestions, _ = predict(title, text)
            print(f"\n=== 文章评分 ===")
            print(f"Predicted popularity: {score:.0f}")
            if suggestions:
                print(f"\n=== 建议 ===")
                for s in suggestions:
                    print(f"  • {s}")


if __name__ == "__main__":
    main()
