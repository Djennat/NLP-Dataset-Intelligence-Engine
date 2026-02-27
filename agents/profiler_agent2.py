import os
import json
import numpy as np
from collections import Counter
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from langdetect import detect

from core.config import agent2_config as config
from core.utils import detect_structure, calculate_noise_ratio

def run_agent2(state):
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    raw_docs = state.get("raw_docs", [])

    if not raw_docs:
        print("[Agent2] No documents found.")
        return state

    texts = []
    doc_ids = []

    for doc in raw_docs:
        try:
            with open(doc["extracted_path"], "r", encoding="utf-8") as f:
                text = f.read()
            texts.append(text)
            doc_ids.append(doc["doc_id"])
        except Exception as e:
            print(f"Error reading {doc['doc_id']}: {e}")

    print("[Agent2] Generating embeddings and extracting topics (Hybrid TF-IDF)...")
    model = SentenceTransformer(config.MODEL_NAME)
    embeddings = model.encode(texts, batch_size=config.EMBEDDING_BATCH_SIZE)

    # ----------------- Clustering (KMeans) - ORIGINAL -----------------
    kmeans = KMeans(
        n_clusters=min(config.NUM_CLUSTERS, len(texts)),
        random_state=config.RANDOM_STATE
    )
    labels = kmeans.fit_predict(embeddings)
    sil_score = silhouette_score(embeddings, labels)

    clusters = {}
    for label, doc_id in zip(labels, doc_ids):
        clusters.setdefault(str(label), []).append(doc_id)

    # ----------------- APPROCHE HYBRIDE TF-IDF -----------------
    cluster_topics = {}
    custom_stop_words = ['and', 'the', 'this', 'that', 'with', 'from', 'also', 'just', 'like', 'said', 'of', 'to', 'in', 'is', 'for']

    for cluster_id in clusters.keys():
        cluster_indices = [i for i, l in enumerate(labels) if str(l) == cluster_id]
        cluster_texts = [texts[i] for i in cluster_indices]
        
        if cluster_texts:
            vectorizer = TfidfVectorizer(stop_words='english', max_features=15)
            tfidf_matrix = vectorizer.fit_transform(cluster_texts)
            importance = np.asarray(tfidf_matrix.mean(axis=0)).ravel().tolist()
            feature_names = vectorizer.get_feature_names_out()
            
            keywords = []
            for i in np.argsort(importance)[::-1]:
                word = feature_names[i]
                if word not in custom_stop_words and len(word) > 2:
                    keywords.append(word)
                if len(keywords) >= 5: break
            cluster_topics[str(cluster_id)] = keywords
        else:
            cluster_topics[str(cluster_id)] = ["unknown"]

    # --- DOSSIER CATEGORIES (Format ORIGINAL cluster_X.json) ---
    categories_dir = os.path.join(config.OUTPUT_DIR, "categories")
    os.makedirs(categories_dir, exist_ok=True)

    for cluster_id, docs in clusters.items():
        cluster_file_path = os.path.join(categories_dir, f"cluster_{cluster_id}.json")
        with open(cluster_file_path, "w", encoding="utf-8") as f:
            json.dump({
                "cluster_id": cluster_id,
                "top_keywords": cluster_topics.get(cluster_id, ["unknown"]),
                "total_documents": len(docs),
                "documents": docs
            }, f, indent=2, ensure_ascii=False)

    # ----------------- Outliers - ORIGINAL -----------------
    distances = kmeans.transform(embeddings)
    min_distances = np.min(distances, axis=1)
    threshold = np.percentile(min_distances, 95)
    outliers = [doc_ids[i] for i, d in enumerate(min_distances) if d > threshold]

    # ----------------- Noise + Structure - ORIGINAL -----------------
    noise_scores = []
    dialogue_count = 0
    code_count = 0
    languages = []

    for text in texts:
        noise_scores.append(calculate_noise_ratio(text))
        dialogue, code = detect_structure(text)
        if dialogue: dialogue_count += 1
        if code: code_count += 1
        try:
            lang = detect(text[:2000])
        except:
            lang = "unknown"
        languages.append(lang)

    avg_noise = float(np.mean(noise_scores))
    dialogue_ratio = dialogue_count / len(texts)
    code_ratio = code_count / len(texts)
    language_distribution = dict(Counter(languages))

    # ----------------- Dataset Type - ORIGINAL -----------------
    if dialogue_ratio > 0.4:
        dataset_type = "chat_dataset"
    elif code_ratio > 0.3:
        dataset_type = "technical_dataset"
    elif len(language_distribution) > 2:
        dataset_type = "multilingual_dataset"
    else:
        dataset_type = "mixed_dataset"

    # ----------------- Profile (SANS topics_per_cluster) -----------------
    dataset_profile = {
        "probable_dataset_type": dataset_type,
        "total_documents": len(texts),
        "cluster_sizes": {k: len(v) for k, v in clusters.items()},
        # topics_per_cluster SUPPRIMÉ ICI
        "clustering_quality_score": round(float(sil_score), 4),
        "avg_noise_ratio": round(avg_noise, 4),
        "dialogue_ratio": round(dialogue_ratio, 4),
        "code_ratio": round(code_ratio, 4),
        "language_distribution": language_distribution,
        "anomalies": {
            "embedding_outliers": outliers
        }
    }

    with open(config.DATASET_PROFILE, "w", encoding="utf-8") as f:
        json.dump(dataset_profile, f, indent=2, ensure_ascii=False)

    # ----------------- Topic Report (AVEC topics_per_cluster) -----------------
    intelligent_summary = {
        "probable_dataset_type": dataset_profile["probable_dataset_type"],
        "cluster_sizes": dataset_profile["cluster_sizes"],
        "topics_per_cluster": cluster_topics, # Toujours présent ici
        "anomalies": dataset_profile["anomalies"]
    }

    with open(config.TOPIC_REPORT, "w", encoding="utf-8") as f:
        json.dump(intelligent_summary, f, indent=2, ensure_ascii=False)

    print(f"[Agent2] Analysis complete. Topics present in topic_report.json but removed from dataset_profile.json")

    return {
        **state,
        "dataset_profile": dataset_profile,
        "clusters": clusters
    }