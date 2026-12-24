---
title: Multi-Tenant RAG Service
emoji: 🔎
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: apache-2.0
short_description: Tenant-filtered retrieval with BGE, Qdrant and a cache
models:
  - BAAI/bge-small-en-v1.5
datasets:
  - rag-datasets/rag-mini-wikipedia
---

# Multi-Tenant RAG Service

Live demo of [RAG-service](https://su394611-del.github.io/RAG-service/) by Sudhanshu Shukla.

- Every search is filtered by tenant. Three are available: a public Wikipedia corpus and two fictional companies.
- Answers are extractive: the best matching sentence, with its source passages. No language model writes the answer.
- The semantic cache is separate for each visitor session and is held in memory only.
- The app does not save or log questions. Do not enter personal or confidential information.

The index is built once, when the Space image is built, so the Space wakes without re-embedding.

API: `POST /ask` with `{"question": "...", "tenant": "wiki", "session": "<random id>"}`.

Passages come from [rag-mini-wikipedia](https://huggingface.co/datasets/rag-datasets/rag-mini-wikipedia) (CC BY 3.0).
Source: https://github.com/su394611-del/RAG-service (`space/`). The Dockerfile builds from a fixed commit of that repository.
