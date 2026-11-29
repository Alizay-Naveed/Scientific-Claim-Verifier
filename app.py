import json

import numpy as np
import streamlit as st
import torch
from huggingface_hub import snapshot_download
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_REPO = 'A-Naveed-019/scifact-claim-verifier'
EMBEDDER_ID = 'BAAI/bge-small-en-v1.5'
QUERY_PREFIX = 'Represent this sentence for searching relevant passages: '
MAX_ABSTRACTS = 5

LABEL_TEXT = {
    'SUPPORT': 'Supports the claim',
    'CONTRADICT': 'Contradicts the claim',
    'NEI': 'Not enough information',
}


@st.cache_resource(show_spinner='Loading models...')
def load_resources():
    path = snapshot_download(MODEL_REPO)
    with open(f'{path}/app_config.json') as f:
        cfg = json.load(f)
    with open(f'{path}/corpus.json') as f:
        corpus = json.load(f)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).eval()
    embedder = SentenceTransformer(EMBEDDER_ID, device='cpu')
    embedder.max_seq_length = 256
    emb = np.load(f'{path}/emb_bge-small.npy')
    return tok, model, embedder, corpus, emb, cfg


def doc_text(doc):
    return doc['title'] + '. ' + ' '.join(doc['abstract'])


def retrieve(claim, embedder, emb, k):
    q = embedder.encode([QUERY_PREFIX + claim], normalize_embeddings=True)[0]
    sims = emb @ q
    top = np.argsort(-sims)[:k]
    return top, sims[top]


def classify(claim, docs, tok, model, label_order, max_len):
    texts = [doc_text(d) for d in docs]
    enc = tok(texts, [claim] * len(texts), truncation='only_first', max_length=max_len,
              padding=True, return_tensors='pt')
    with torch.no_grad():
        logits = model(**enc).logits.numpy()
    e = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probs = e / e.sum(axis=-1, keepdims=True)
    results = []
    for d, p in zip(docs, probs):
        j = int(p.argmax())
        results.append({'title': d['title'], 'abstract': d['abstract'],
                        'label': label_order[j], 'confidence': float(p[j])})
    return results


def overall_verdict(results):
    labels = {r['label'] for r in results}
    if {'SUPPORT', 'CONTRADICT'} <= labels:
        return 'Mixed evidence', 'warning'
    if 'SUPPORT' in labels:
        return 'Supported', 'success'
    if 'CONTRADICT' in labels:
        return 'Refuted', 'error'
    return 'Not enough information', 'info'


def answer(question, docs, embedder, top_n=3):
    pairs = [(d['title'], s) for d in docs for s in d['abstract']]
    S = embedder.encode([s for _, s in pairs], normalize_embeddings=True)
    q = embedder.encode([QUERY_PREFIX + question], normalize_embeddings=True)[0]
    best = np.argsort(-(S @ q))[:top_n]
    return [pairs[i] for i in best]


def main():
    st.set_page_config(page_title='Scientific Claim Verifier')
    st.title('Scientific Claim Verifier')
    st.caption('Checks a claim against the 5,183 research abstracts in the SciFact corpus. '
               'Claims outside this biomedical corpus will mostly return "not enough information". '
               'Research prototype, not medical advice.')

    tok, model, embedder, corpus, emb, cfg = load_resources()

    claim = st.text_area('Claim', height=90,
                         placeholder='Vitamin D supplementation reduces the risk of respiratory infections.')
    k = st.slider('Number of abstracts to check', 1, MAX_ABSTRACTS, 3)

    if st.button('Verify', type='primary') and claim.strip():
        with st.spinner('Checking evidence...'):
            idx, _ = retrieve(claim.strip(), embedder, emb, k)
            docs = [corpus[int(i)] for i in idx]
            st.session_state['results'] = classify(claim.strip(), docs, tok, model,
                                                   cfg['label_order'], cfg['max_len'])

    results = st.session_state.get('results')
    if not results:
        return

    verdict, kind = overall_verdict(results)
    getattr(st, kind)(f'**{verdict}**')
    for r in results:
        with st.expander(f"{LABEL_TEXT[r['label']]} ({r['confidence']:.0%}) - {r['title']}"):
            st.write(' '.join(r['abstract']))

    st.subheader('Follow-up question')
    question = st.text_input('Ask about these abstracts',
                             placeholder='Which study reports the strongest effect?')
    if question.strip():
        for title, sentence in answer(question.strip(), results, embedder):
            st.markdown(f'- {sentence}  \n  *{title}*')


main()
