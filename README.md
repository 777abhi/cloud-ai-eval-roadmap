# Cloud AI Evaluation & Azure AI Foundry QE Roadmap

Reference codebase for the 7-day **Cloud AI Evaluation & Azure AI Foundry QE** track on the QE Strategy portal.

Every lab runs **100% offline and deterministically** using Python 3.10+ standard library (`unittest`) with zero external dependencies. All scenarios are modeled on regulated financial & consumer services workloads (policy/account Q&A, billing dispute & claims assistance, and enterprise customer support).

## 7-Day Curriculum & Lab Layout

| Day | Folder | Focus |
|-----|--------|-------|
| 1 | `day-1-endpoints-rbac` | Pinned model deployment versions, Managed Identity & least-privilege RBAC checks, 429 `Retry-After` handling, circuit-breaker fallback |
| 2 | `day-2-eval-harness-judge` | Rubric-based groundedness/relevance/coherence scoring, Cohen's kappa human-vs-judge calibration, position & verbosity bias detection |
| 3 | `day-3-content-safety` | Local Azure AI Content Safety simulator (0/2/4/6 severity thresholds across Hate/SelfHarm/Violence/Sexual), Prompt Shield jailbreak detection, FPR/FNR corpus metrics |
| 4 | `day-4-hybrid-vector-rag` | Hybrid BM25 + dense cosine search with Reciprocal Rank Fusion (RRF), Recall@K / MRR / NDCG@K, index freshness SLA, and ACL/RBAC chunk filtering |
| 5 | `day-5-prompt-lineage` | SHA-256 content-addressed prompt/config/golden-dataset manifests, tamper detection, and deterministic model-upgrade regression diffing |
| 6 | `day-6-genai-telemetry` | OpenTelemetry GenAI semantic conventions (`gen_ai.*`), p95 latency & token-cost SLO budgets, and rolling-window quality/cost drift alerts |
| 7 | `day-7-ci-release-gate` | Multi-metric CI/CD release gate (`gate.py`) + `azure-pipelines.yml` (Azure DevOps) and `.github/workflows/ai-eval-gate.yml` (GitHub Actions) |

## Quick Start

```bash
chmod +x run_all.sh
./run_all.sh                         # Run all 7 days + CI/CD release gate

npm run test:day1                    # Run a single day
python3 day-7-ci-release-gate/gate.py  # Run release gate (exit 0 = OPEN, 1 = CLOSED)
```

## Adapting to Live Azure AI Foundry Environments

When promoting these offline QE contracts into a live Azure AI Foundry / Azure OpenAI project, swap the local simulators in `cloudaieval/` for live SDK clients authenticated via **Managed Identity** (`DefaultAzureCredential`) — never commit static API keys:

```bash
# Required environment variables for live Azure AI Foundry evaluation runs
export AZURE_AI_PROJECT_ENDPOINT="https://<your-foundry-resource>.services.ai.azure.com/api/projects/<project-name>"
export AZURE_OPENAI_ENDPOINT="https://<your-openai-resource>.openai.azure.com/"
export AZURE_OPENAI_DEPLOYMENT="policy-qa-gpt4o-prod"
export AZURE_OPENAI_MODEL_VERSION="2024-08-06"
export AZURE_CONTENT_SAFETY_ENDPOINT="https://<your-content-safety>.cognitiveservices.azure.com/"
export AZURE_SEARCH_ENDPOINT="https://<your-ai-search>.search.windows.net"
export AZURE_SEARCH_INDEX="regulated-policy-kb-v1"
export APPLICATIONINSIGHTS_CONNECTION_STRING="InstrumentationKey=..."
```

### Live Adapter Mapping

- **Day 1 (`cloudaieval/endpoints.py`)**: Use `azure-identity` (`DefaultAzureCredential`) with `azure-ai-inference` (`ChatCompletionsClient`), assigning only `Cognitive Services OpenAI User` on the managed identity.
- **Day 2 (`cloudaieval/evaluator.py`)**: Plug into `azure-ai-evaluation` (`GroundednessEvaluator`, `RelevanceEvaluator`, `CoherenceEvaluator`) or Promptfoo / DeepEval while keeping `cohens_kappa` and bias checks in CI.
- **Day 3 (`cloudaieval/safety.py`)**: Connect to `azure-ai-contentsafety` (`ContentSafetyClient`) and Azure AI Prompt Shields with identical 0/2/4/6 severity policies.
- **Day 4 (`cloudaieval/rag.py`)**: Connect to Azure AI Search hybrid queries (`vector_queries` + BM25 + `filter="allowed_roles/any(r: r eq 'support_agent')"`).
- **Day 6 (`cloudaieval/telemetry.py`)**: Export `gen_ai.*` spans via `opentelemetry-sdk` and `azure-monitor-opentelemetry` to Azure Monitor / Application Insights.
