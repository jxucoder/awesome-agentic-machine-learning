# Awesome Agentic ML [![Awesome](https://awesome.re/badge.svg)](https://awesome.re)

Agentic ML refers to autonomous AI systems that can plan, execute, and iterate on machine learning workflows with minimal human intervention—from data preprocessing to model training, evaluation, and deployment.

🤖 *This resource list is maintained with the help of [Claude](https://www.anthropic.com/claude) by Anthropic.*

---

## Scope: What Counts as Agentic ML?

A resource belongs in this list when it demonstrates autonomous, closed-loop progress on machine learning workflows (not just general-purpose agent behavior).

**Inclusion checklist (meet at least 3 of 4):**

- Goal-directed ML planning (selects or revises strategy for an ML objective)
- Tool-using execution across ML lifecycle stages (data prep, feature engineering, model training, evaluation, experimentation)
- Iterative feedback loop (uses metrics/errors/results to revise actions)
- Empirical ML outcome (benchmark, competition result, ablation, or measurable improvement)

**Exclude or deprioritize:**

- Generic web/desktop/coding agents without meaningful ML workflow contribution
- Social-only announcements without a primary technical source (paper/repo/blog)
- Stale resources unless there is a substantive new release/update in the recent window

---

## Research Assistant Agent

This repository runs a weekly **Research Assistant Agent** via GitHub Actions to scout and triage potential additions.

- Workflow: `.github/workflows/weekly-resource-research.yml`
- Primary curation model: `gpt-5.3-codex` with `xhigh` effort
- Default Grok scout model: `grok-4-1-fast-reasoning` (override with `GROK_MODEL` repository variable)
- Signal sources: xAI Grok social scout + arXiv RSS scout + Codex curation pass with live web search validation

**Behavior:**

- If high-confidence additions are found, the agent updates `README.md` and opens a draft PR with a supporting suggestion log.
- If no high-confidence additions are found, the agent opens an issue log with the weekly scout outputs (instead of forcing changes).
- The agent applies the inclusion checklist in this README and avoids generic non-ML-workflow agent news.

---

## Contents

- [Research Assistant Agent](#research-assistant-agent)
- [Frameworks & Platforms](#frameworks--platforms)
- [AutoML Agents](#automl-agents)
- [Research Papers](#research-papers)
  - [Benchmarks & Evaluation](#benchmarks--evaluation)
  - [Autonomous Data Science Agents](#autonomous-data-science-agents)
  - [Multi-Agent Systems](#multi-agent-systems)
  - [Search & Planning Methods](#search--planning-methods)
  - [Domain-Specific Agentic ML](#domain-specific-agentic-ml)
  - [LLM-Based ML Optimization](#llm-based-ml-optimization)
  - [Surveys](#surveys)
  - [Foundation Models for ML](#foundation-models-for-ml)
- [Datasets & Benchmarks](#datasets--benchmarks)
- [MLE-bench Leaderboard](#mle-bench-leaderboard)
- [Related Resources](#related-resources)
- [Contributing](#contributing)

---

## Frameworks & Platforms

*End-to-end platforms and frameworks for building agentic ML systems.*

| Project | Description | Stars |
|---------|-------------|-------|
| [AlphaEvolve](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/) | Google DeepMind's evolutionary coding agent for scientific and algorithmic discovery using Gemini. | - |
| [AutoGluon](https://github.com/autogluon/autogluon) | Open-source AutoML toolkit by Amazon with foundational models and LLM agents. | ![GitHub stars](https://img.shields.io/github/stars/autogluon/autogluon?style=flat-square) |
| [EvoAgentX](https://github.com/ANative-Lab/EvoAgentX) | Open-source framework for building, evaluating, and evolving LLM-based agentic workflows. EMNLP 2025. | ![GitHub stars](https://img.shields.io/github/stars/ANative-Lab/EvoAgentX?style=flat-square) |
| [EvoMaster](https://github.com/sjtu-sai-agents/EvoMaster) | Foundational auto-research agent framework for self-evolving scientific agents, including ML-Master and MLE-bench Lite workflows. | ![GitHub stars](https://img.shields.io/github/stars/sjtu-sai-agents/EvoMaster?style=flat-square) |
| [Karpathy](https://github.com/K-Dense-AI/karpathy) | Agentic ML Engineer using Claude Code SDK and Google ADK. By K-Dense. | ![GitHub stars](https://img.shields.io/github/stars/K-Dense-AI/karpathy?style=flat-square) |
| [K-Dense Web](https://k-dense.ai/) | Autonomous AI Scientist platform with dual-loop multi-agent system for research, coding, and ML. | - |
| [OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve) | Open-source implementation of Google DeepMind's AlphaEvolve for evolutionary code optimization. | ![GitHub stars](https://img.shields.io/github/stars/algorithmicsuperintelligence/openevolve?style=flat-square) |
| [TSFLab](https://github.com/D2I-Group/TSFLab) | Self-improving workbench that equips coding agents for time-series forecasting research, benchmarking, and maintenance. | ![GitHub stars](https://img.shields.io/github/stars/D2I-Group/TSFLab?style=flat-square) |

---

## AutoML Agents

*LLM-powered agents for automated machine learning pipelines.*

| Project | Description | Stars |
|---------|-------------|-------|
| [Agent Laboratory](https://github.com/SamuelSchmidgall/AgentLaboratory) | Autonomous research framework with specialized agents for literature review, experimentation, and report writing. | ![GitHub stars](https://img.shields.io/github/stars/SamuelSchmidgall/AgentLaboratory?style=flat-square) |
| [AIBuildAI](https://github.com/aibuildai-inc/AI-Build-AI) | Hierarchical agent for automatically building AI models from task descriptions and training data. | ![GitHub stars](https://img.shields.io/github/stars/aibuildai-inc/AI-Build-AI?style=flat-square) |
| [AIDE](https://github.com/WecoAI/aideml) | AI-powered data science agent using tree search for solution exploration. | ![GitHub stars](https://img.shields.io/github/stars/WecoAI/aideml?style=flat-square) |
| [AIRA-dojo](https://github.com/facebookresearch/aira-dojo) | Meta's AI research agents using search policies (Greedy, MCTS, Evolutionary). | ![GitHub stars](https://img.shields.io/github/stars/facebookresearch/aira-dojo?style=flat-square) |
| [AiScientist](https://github.com/AweAI-Team/AiScientist) | File-as-Bus long-horizon ML research agent for paper reproduction and Kaggle-style MLE workflows. | ![GitHub stars](https://img.shields.io/github/stars/AweAI-Team/AiScientist?style=flat-square) |
| [AutoGluon Assistant](https://github.com/autogluon/autogluon-assistant) | Multi-agent system for end-to-end multimodal ML automation. Also known as MLZero. | ![GitHub stars](https://img.shields.io/github/stars/autogluon/autogluon-assistant?style=flat-square) |
| [AutoMind](https://github.com/zjunlp/AutoMind) | Adaptive agent with expert knowledge base from 455 Kaggle competitions and tree search. By ZJU NLP. | ![GitHub stars](https://img.shields.io/github/stars/zjunlp/AutoMind?style=flat-square) |
| [AutoML-Agent](https://github.com/DeepAuto-AI/automl-agent) | Multi-Agent LLM Framework for Full-Pipeline AutoML. | ![GitHub stars](https://img.shields.io/github/stars/DeepAuto-AI/automl-agent?style=flat-square) |
| [BobFlow](https://github.com/Texera/bobflow) | Data science agent that iteratively builds and executes dataflow programs, with analyst inspection of the workflow. | ![GitHub stars](https://img.shields.io/github/stars/Texera/bobflow?style=flat-square) |
| [Data Interpreter](https://github.com/FoundationAgents/MetaGPT) | LLM agent for data science using hierarchical graph modeling and programmable node generation. Part of MetaGPT. ICLR 2025. | ![GitHub stars](https://img.shields.io/github/stars/FoundationAgents/MetaGPT?style=flat-square) |
| [DS-Agent](https://github.com/guosyjlu/DS-Agent) | Automated data science agent using case-based reasoning from Kaggle. ICML 2024. | ![GitHub stars](https://img.shields.io/github/stars/guosyjlu/DS-Agent?style=flat-square) |
| [EvoDS](https://github.com/usail-hkust/EvoDS) | Self-evolving data science agent that learns reusable skills and compresses long-horizon context. KDD 2026. | ![GitHub stars](https://img.shields.io/github/stars/usail-hkust/EvoDS?style=flat-square) |
| [FM Agent](https://github.com/baidubce/FM-Agent) | Baidu's foundation model agent for ML engineering tasks. | ![GitHub stars](https://img.shields.io/github/stars/baidubce/FM-Agent?style=flat-square) |
| [FOREAGENT](https://github.com/zjunlp/predict-before-execute) | Predict-then-Verify ML agent using run-free preference prediction to reduce expensive execution loops. | ![GitHub stars](https://img.shields.io/github/stars/zjunlp/predict-before-execute?style=flat-square) |
| [InternAgent](https://github.com/InternScience/SageAgent) | Unified framework for long-horizon scientific discovery, including ML algorithm design (InternAgent-1.5). The MLE-bench entry used DeepSeek-R1. | ![GitHub stars](https://img.shields.io/github/stars/InternScience/SageAgent?style=flat-square) |
| [LADS (LightAutoDS)](https://github.com/sb-ai-lab/LADS) | Multi-AutoML agentic system combining LLM code generation with AutoGluon, LightAutoML, and FEDOT. | ![GitHub stars](https://img.shields.io/github/stars/sb-ai-lab/LADS?style=flat-square) |
| [MLEvolve](https://github.com/InternScience/MLEvolve) | Self-evolving multi-agent framework for ML algorithm discovery using progressive Monte Carlo graph search and retrospective memory. | ![GitHub stars](https://img.shields.io/github/stars/InternScience/MLEvolve?style=flat-square) |
| [MLE-STAR](https://research.google/blog/mle-star-a-state-of-the-art-machine-learning-engineering-agents/) | Google's ML engineering agent using web search and targeted code block refinement. Built with ADK. | - |
| [ML-Master](https://github.com/sjtu-sai-agents/ML-Master) | AI-for-AI agent integrating exploration and reasoning with adaptive memory. By SJTU SAI. | ![GitHub stars](https://img.shields.io/github/stars/sjtu-sai-agents/ML-Master?style=flat-square) |
| [MLExpert](https://github.com/InternScience/MLExpert) | 35B mixture-of-experts model post-trained for long-horizon autonomous machine learning engineering. | ![GitHub stars](https://img.shields.io/github/stars/InternScience/MLExpert?style=flat-square) |
| [OpenHands](https://github.com/OpenHands/OpenHands) | Open-source AI software development agent adaptable to ML tasks. | ![GitHub stars](https://img.shields.io/github/stars/OpenHands/OpenHands?style=flat-square) |
| [OpenRSI](https://github.com/FrontisAI/OpenRSI) | Open stack for recursive self-improvement in machine learning engineering, including OpenMLE and Frontis-MA1. | ![GitHub stars](https://img.shields.io/github/stars/FrontisAI/OpenRSI?style=flat-square) |
| [R&D-Agent](https://github.com/microsoft/RD-Agent) | Microsoft's research & development agent for ML tasks. | ![GitHub stars](https://img.shields.io/github/stars/microsoft/RD-Agent?style=flat-square) |
| [Repo2Reproduce](https://github.com/AMD-AGI/Repo2Reproduce) | Skill-guided agent that reproduces a reported ML result from the paper and its repository, including ROCm porting. | ![GitHub stars](https://img.shields.io/github/stars/AMD-AGI/Repo2Reproduce?style=flat-square) |
| [SELA](https://github.com/FoundationAgents/MetaGPT/tree/main/metagpt/ext/sela) | Tree-Search Enhanced LLM Agents for AutoML using MCTS. Part of MetaGPT. | ![GitHub stars](https://img.shields.io/github/stars/FoundationAgents/MetaGPT?style=flat-square) |

---

## Research Papers

*Academic papers on agentic ML, autonomous ML systems, and LLM-based ML agents.*

### Benchmarks & Evaluation

*Papers introducing benchmarks and evaluation methodologies for agentic ML systems.*

- **MLE-bench: Evaluating Machine Learning Agents on Machine Learning Engineering** (2024) - [Paper](https://arxiv.org/abs/2410.07095) | [Code](https://github.com/openai/mle-bench)  
  Benchmark by OpenAI with 75 Kaggle competitions for evaluating ML engineering agents.

- **MLE-Smith: Scaling MLE Tasks with Automated Multi-Agent Pipeline** (2025) - [Paper](https://arxiv.org/abs/2510.07307)  
  Automated pipeline transforming raw datasets into competition-style MLE challenges.

- **MLAgentBench: Evaluating Language Agents on Machine Learning Experimentation** (ICML 2024) - [Paper](https://openreview.net/forum?id=1Fs1LvjYQW)  
  Benchmark for evaluating LLM agents on ML research tasks including model training and debugging.

- **MLR-Bench: Evaluating AI Agents on Open-Ended Machine Learning Research** (2025) - [Paper](https://arxiv.org/abs/2505.19955)  
  Benchmark with 201 research tasks from NeurIPS, ICLR, and ICML. Includes MLR-Judge for automated evaluation.

- **DataSciBench: An LLM Agent Benchmark for Data Science** (2025) - [Paper](https://arxiv.org/abs/2502.13897) | [Code](https://github.com/THUDM/DataSciBench)
  Comprehensive benchmark with Task-Function-Code (TFC) framework for rigorous evaluation of LLMs on data science tasks.

- **LMR-BENCH: Can LLM Agents Reproduce NLP Research?** (EMNLP 2025) - [Paper](https://aclanthology.org/2025.emnlp-main.314/)
  Tasks LLM agents with reproducing functions from NLP research papers. Tests understanding of scientific methods and implementation.

- **DS-1000: A Natural and Reliable Benchmark for Data Science Code Generation** (2022) - [Paper](https://arxiv.org/abs/2211.11501)
  1,000 data science problems from StackOverflow covering NumPy, Pandas, SciPy, Scikit-learn, Matplotlib, PyTorch, and TensorFlow.

- **MLE-Dojo: Interactive RL Environment for Machine Learning Engineering** (2025) - [Paper](https://arxiv.org/abs/2505.07782)
  Transforms MLE-bench into a Gym-style RL environment with 200+ Kaggle competitions, enabling agent training via supervised fine-tuning and reinforcement learning.

- **Agent^2 RL-Bench: Can LLM Agents Engineer Agentic RL Post-Training?** (2026) - [Paper](https://arxiv.org/abs/2604.10547) | [Code](https://github.com/microsoft/RD-Agent/blob/main/rdagent/scenarios/rl/autorl_bench/README.md)
  Benchmark for agents that autonomously design, implement, debug, and execute RL post-training pipelines.

- **Ambig-DS: A Benchmark for Task-Framing Ambiguity in Data-Science Agents** (2026) - [Paper](https://arxiv.org/abs/2605.09698) | [Data](https://huggingface.co/datasets/anonymous222bit/Ambig-DS-T)
  Diagnostic suites for silent target and objective misframing in data-science agents, built on DSBench and MLE-bench.

- **DSGym: A Holistic Framework for Evaluating and Training Data Science Agents** (2026) - [Paper](https://arxiv.org/abs/2601.16344) | [Code](https://github.com/fannie1208/DSGym)
  Modular execution framework and task suite for evaluating and training data science agents in self-contained environments.

- **FML-bench: A Controlled Study of AI Research Agent Strategies from the Perspective of Search Dynamics** (2026) - [Paper](https://arxiv.org/abs/2605.17373) | [Code](https://github.com/qrzou/FML-bench)
  Benchmark with 18 fundamental ML research tasks and process-level metrics for studying agent search dynamics.

- **Assembling Insights for Agentic Machine Learning Engineering Systems** (2026) - [Paper](https://arxiv.org/abs/2610.04927)
  Introduces MLE-InsightBench, 160 Kaggle competitions across 12 domains, and MLE-InsightForge, which builds domain, competition, and improvement insights from source tasks that cannot leak the held-out target.

- **CausalDS: Benchmarking Causal Reasoning in Data-Science Agents** (2026) - [Paper](https://arxiv.org/abs/2607.08093) | [Code](https://github.com/andleb/causalds)
  Synthetic causal scenes with tool-using data-science tasks across Pearl's ladder, including graded abstention when a target is not identified.

- **DeltaML-Bench: Evaluating Machine Learning Agents on Real-World Research Repositories** (2026) - [Paper](https://arxiv.org/abs/2608.19653) | [Code](https://github.com/AlgorithmicResearchGroup/deltaml-bench-vivaria)
  48 tasks that ask agents to improve published baselines inside imperfect research repositories, with measurements of specification gaming.

- **DSAgentBench: Can Agents Automate End-to-End Data-Science Workflows in Real Computer Environments?** (EMNLP 2026) - [Paper](https://arxiv.org/abs/2608.10366) | [Code](https://github.com/vis-nlp/DSAgentBench)
  275 desktop tasks spanning the data-science lifecycle, graded by deterministic checks of analysis, visuals, and model performance.

- **RECLAIM: Can Agents Reproduce the Claims of Machine Learning Papers?** (2026) - [Paper](https://arxiv.org/abs/2609.28850)
  100 NeurIPS 2025 papers with a pre-specified result, success criterion, and GPU-hour budget, split into run, retrain, and reimplement tiers.

- **Auto-Research Arena: Benchmarking and Advancing Auto-Research in Language Modeling** (2026) - [Paper](https://arxiv.org/abs/2610.35866) | [Code](https://github.com/Auto-Research-Arena/auto-research-arena)
  Multi-target benchmark for autonomous research on language-model pretraining, with nine targets across model quality, data, training, and inference efficiency. The paper reports that a simple sequential-search baseline outperforms several more elaborate harnesses.

- **AutoRSE: Evaluating LLM Agents as Recommendation Engineers for Self-Evolving Recommender Systems** (2026) - [Paper](https://arxiv.org/abs/2610.37228) | [Code](https://github.com/Ray-Tiann/AutoRSE)
  Framework for evaluating agents that autonomously improve recommendation models on six industrial-grade tasks. The paper reports an average relative improvement of 16.1% on five of the six tasks, mostly from tuning, training strategy, and ensembling.

- **From AutoResearch to Continual AutoResearch: Do Agents Learn Across Tasks?** (2026) - [Paper](https://arxiv.org/abs/2611.05108)
  Compares persistent and reset copies of the same agent on matched streams covering synthetic tasks, symbolic regression, forecasting, and tabular AutoML. The paper reports that persistent state improves research efficiency for all five frontier agents, without a consistent gain in final held-out solutions.

- **ReproBridge: Building Reproducibility into ML Research Artifacts** (2026) - [Paper](https://arxiv.org/abs/2611.08452) | [Project](https://wyyyb.github.io/reprobridge_website/)
  Agent workflow that saves a refined codebase, environment, launchers, and reproduction guide from an ML reproduction attempt. On 1,029 tasks from 36 papers, the paper reports mean reproduction success rising from 76.4% to 92.6%.

- **PostTrainBench: Can LLM Agents Automate LLM Post-Training?** (ICML 2026) - [Paper](https://arxiv.org/abs/2603.08640) | [Code](https://github.com/aisa-group/PostTrainBench)
  Benchmark for agents that post-train a base LLM for 10 hours on one H100, with no prescribed strategy. The paper reports 23.2% for the best agent vs. 51.1% for official instruction-tuned models, and 89% for GPT-5.1 Codex Max on BFCL with Gemma-3-4B vs. 67% for the official model.

- **CompressionBench: How can your coding agents compress LLMs?** (2026) - [Paper](https://arxiv.org/abs/2611.06858) | [Code](https://github.com/Infini-AI-Lab/Compression-Bench)
  A coding agent compresses a checkpoint under a storage limit and time budget, guided by perplexity, and must return weights plus executable inference code. The paper reports that 29 of 36 submissions pass verification, and that the lowest-perplexity design per task averages a 3.4% perplexity increase over BF16 with 77.33% downstream accuracy vs. 79.56% for BF16.

- **BioXArena-Pro: a research-grade benchmark for autonomous biomedical machine learning agents** (2026) - [Paper](https://arxiv.org/abs/2611.13994) | [Code](https://github.com/mbzuai-ai4bio/BioXArena-Pro) | [Data](https://huggingface.co/datasets/mbzuai-ai4bio/BioXArena-Pro-Public)
  64 research-level modelling tasks from eight biomedical domains, most holding out whole biological units. The paper reports a best score of 55.1 of 100 across 22 agent configurations, and that published methods trail by 8.2 points on rebuilt tasks.

- **CastWorld: Benchmarking Context-Aware Agentic Time Series Forecasting Beyond Predictive Accuracy** (2026) - [Paper](https://arxiv.org/abs/2611.15262) | [Code](https://github.com/CastWorld-Bench/CastWorld)
  Benchmark with 25 real-world datasets across 8 domains and a 49-tool harness that revises forecasts as agents gather evidence. The paper reports that allowing evidence acquisition during refinement improves task-aware forecast scores for all three evaluated models.

- **The Placebo Improvement: Stress-Testing False Claims by Autonomous Research Agents** (NeurIPS 2026 Workshop) - [Paper](https://arxiv.org/abs/2612.02507)
  Null-control study of research agents on a tabular classification task where every patch leaves validation accuracy unchanged. At a 2.5 point displayed score gap, the paper reports higher false-claim rates under a goal-directed yes-or-no protocol than under an honest protocol for all nine model configurations, including a rise from 16% (5 of 32) to 96% (23 of 24) for Claude Opus 4.5.

- **Fantastic ML Discoveries and Where to Find Them: Expert-Verified Evaluation of Agents at the Frontier of ML Research** (2026) - [Paper](https://arxiv.org/abs/2612.03329) | [Code](https://github.com/imbernoulli/fantastic-ml) | [Project](https://fantastic-ml.com)
  Expert-verified benchmark of 48 frontier ML research tasks, plus FanML-Alchemy, a question-answering set that predicts agent performance without a full run. The paper reports that on 45 of 48 tasks at least one frontier model outperforms the best human method, while expert review finds some non-trivial improvements and mostly shallow reuse of existing techniques.

- **Repo2Reproduce: An Agentic System Guided by Skills and Tools for Reproducing ML Research on AMD ROCm** (2026) - [Paper](https://arxiv.org/abs/2612.07445) | [Code](https://github.com/AMD-AGI/Repo2Reproduce)
  Skill-guided agent that recovers a paper's experimental settings, runs the experiment, and checks the reported claim, including ROCm porting. On Repo2ReproduceBench (25 tasks), the paper reports the claim-level match rate rising from 52% to 84% versus a general-purpose coding agent.

- **A harness for evaluating coding agents that build surrogate models** (2026) - [Paper](https://arxiv.org/abs/2612.39727) | [Code](https://github.com/PredictiveScienceLab/surrogate-agent-harness)
  Harness that freezes the task, time limit, session isolation, and grading on a held-out test set while varying only the tooling given to a coding agent that must deliver a surrogate model. Across 10 problems, from tabular datasets to PDE solves, and three tooling levels, the paper reports a passing surrogate in 283 of 300 sessions.

- **DogmaBench: Evaluating AI Agents on Cross-Modal Biomolecular Research Across the Central Dogma** (2026) - [Paper](https://arxiv.org/abs/2612.40388) | [Code](https://github.com/SEEK-Bio/DogmaBench) | [Data](https://huggingface.co/datasets/SEEK-Bio/DogmaBench) | [Project](https://dogmabench.com/)
  46 long-horizon tasks built from published wet-lab experiments across DNA, RNA, protein, and cross-modal complexes, graded in isolated containers. The paper reports that the top system solves 67.4% of tasks.

### Autonomous Data Science Agents

*LLM agents for end-to-end data science automation with case-based reasoning and knowledge retrieval.*

- **DS-Agent: Automated Data Science by Empowering LLMs with Case-Based Reasoning** (ICML 2024) - [Paper](https://arxiv.org/abs/2402.17453) | [Code](https://github.com/guosyjlu/DS-Agent)
  Two-stage framework (development + deployment) using case-based reasoning from Kaggle. GPT-4 achieves 100% success rate in development stage.

- **Agent Laboratory: Using LLM Agents as Research Assistants** (2025) - [Paper](https://arxiv.org/abs/2501.04227) | [Code](https://github.com/SamuelSchmidgall/AgentLaboratory)
  End-to-end autonomous research framework with specialized agents (PhD, Postdoc, ML Engineer, Professor) for literature review, experimentation, and report writing. 84% cost reduction vs. prior methods.

- **DataMaster: Data-Centric Autonomous AI Research** (2026) - [Paper](https://arxiv.org/abs/2605.10906)
  Data-agent framework using tree-structured search, shared data pools, and cumulative memory to optimize datasets through downstream feedback.

- **AdaPRA: Process Reward Agents with Adaptive Rubrics for Data Science** (2026) - [Paper](https://arxiv.org/abs/2610.33245) | [Code](https://github.com/atharva-naik/AdaPRA)
  Persistent data-science harness whose process-reward agent checks the workspace against task-adaptive rubrics. The paper reports gains of 24.5 and 14.8 leaderboard-percentile points for an 80B Qwen model on DSPredict-Easy and DSPredict-Hard.

- **EvoDS: Self-Evolving Autonomous Data Science Agent with Skill Learning and Context Management** (KDD 2026) - [Paper](https://arxiv.org/abs/2606.03841) | [Code](https://github.com/usail-hkust/EvoDS)
  Learns reusable executable skills and when to compress long-horizon context. The paper reports a 28.9% average improvement over open-source data science agents on four benchmarks.

- **BobFlow: Towards Human-Agent Collaborative Data Science Using Dataflows** (2026) - [Paper](https://arxiv.org/abs/2611.05761) | [Code](https://github.com/Texera/bobflow)
  An agent iteratively builds and executes dataflow programs for data science tasks, while an analyst can inspect and correct the workflow. The paper reports accuracy gains of up to 18.6 points at just over one third the inference cost of a script-based ReAct agent.

- **Copanion: Towards a Trustworthy Autonomous Research Agent** (2026) - [Paper](https://arxiv.org/abs/2612.04936)
  Research agent that evolves methods from experience, records evidence contracts, and accepts intermittent human steering. Across open-ended research, ML engineering, and LLM post-training, the paper reports 7.0% higher paper-review scores than the strongest baseline, recommender models above human-designed and Codex-developed methods, and 25% higher reasoning accuracy than Codex on post-training.

### Multi-Agent Systems

*Frameworks using multiple specialized agents for end-to-end ML pipelines.*

- **AIBuildAI: An AI Agent for Automatically Building AI Models** (2026) - [Paper](https://arxiv.org/abs/2604.14455) | [Code](https://github.com/aibuildai-inc/AI-Build-AI)
  Hierarchical manager, designer, coder, and tuner agents for end-to-end AI model development on MLE-bench tasks.

- **AIBuildAI-2: A Knowledge-Enhanced Agent for Automatically Building AI Models** (2026) - [Paper](https://arxiv.org/abs/2605.27873)
  Extends AIBuildAI with a hierarchical external knowledge system that loads task-relevant documents and writes completed runs back as new knowledge. The paper reports a 70.7% MLE-bench medal rate.

- **Humanize MLE Agents: Multi-Agent Session Alternation Beyond Single-Agent Limits** (2026) - [Paper](https://arxiv.org/abs/2610.13494) | [Code](https://github.com/humanfia/hma)
  Alternates two coding agents on one MLE workspace, resetting context and capping experiments per session. The paper reports a 78.2% any-medal rate on the 75 MLE-bench tasks.

- **iML: Executable, Problem-Grounded, and Broadly Exploratory Code-Driven AutoML** (2026) - [Paper](https://arxiv.org/abs/2602.13937)
  Multi-agent AutoML system that profiles the task, writes a blueprint, and generates modular pipelines with interface checks, execution, and iterative debugging. The paper reports a 90% valid-submission rate and a 45% medal rate on MLE-bench.

- **AutoML-Agent: A Multi-Agent LLM Framework for Full-Pipeline AutoML** (ICML 2025) - [Paper](https://openreview.net/forum?id=p1UBWkOvZm) | [Code](https://github.com/DeepAuto-AI/automl-agent)  
  Multi-agent system with data, model, and operation agents for full-pipeline automation.

- **AutoAgents: Generating Specialized Agents for End-to-End Machine Learning Pipelines** (2024) - [Paper](https://arxiv.org/abs/2410.03521)
  Dynamically composes specialized agents across data prep, training, and evaluation stages, with reported AutoML task speedups.

- **LightAutoDS-Tab: Multi-AutoML Agentic System for Tabular Data** (2025) - [Paper](https://arxiv.org/abs/2507.13413) | [Code](https://github.com/sb-ai-lab/LADS)  
  Combines LLM-based code generation with multiple AutoML tools (AutoGluon, LightAutoML, FEDOT).

- **MLZero: A Multi-Agent System for End-to-end Machine Learning Automation** (NeurIPS 2025) - [Paper](https://arxiv.org/abs/2505.13941) | [Code](https://github.com/autogluon/autogluon-assistant)  
  Transforms raw multimodal data into ML solutions with zero human intervention.

- **SmartDS-Solver: Agentic AI for Vertical Domain Problem Solving in Data Science** (ICLR 2026 Submission) - [Paper](https://openreview.net/forum?id=r7gmePFADZ)
  Reasoning-centric system with SARTE algorithm for data science problem solving.

- **AutoKaggle: A Multi-Agent Framework for Autonomous Data Science Competitions** (2024) - [Paper](https://arxiv.org/abs/2410.20424)
  Multi-agent framework for autonomous Kaggle competitions with 85% valid submission rate. Iterative development with code execution, debugging, and unit testing.

- **The AI Data Scientist** (2025) - [Paper](https://arxiv.org/abs/2508.18113)
  Multi-subagent architecture with six specialized subagents (Data Cleaning, Hypothesis, Preprocessing, Feature Engineering, Model Training, Call-to-Action) for end-to-end workflows.

- **Data Interpreter: An LLM Agent for Data Science** (ICLR 2025) - [Paper](https://arxiv.org/abs/2402.18679) | [Code](https://github.com/FoundationAgents/MetaGPT)
  Hierarchical graph modeling with programmable node generation. Outperforms AutoGen on ML benchmarks.

- **MetaAgent: Automatically Constructing Multi-Agent Systems Based on Finite State Machines** (ICML 2025) - [Paper](https://arxiv.org/abs/2507.22606)
  FSM-based framework that auto-generates multi-agent systems with state traceback for self-correction. Matches or exceeds human-designed systems.

- **Toward Autonomous Long-Horizon Engineering for ML Research** (2026) - [Paper](https://arxiv.org/abs/2604.13018) | [Code](https://github.com/AweAI-Team/AiScientist)
  AiScientist coordinates specialist agents through durable workspace artifacts for paper reproduction and MLE competition workflows.

- **Agent Stack for ML Training Lifecycle: Generation, Validation, and Optimization** (2026) - [Paper](https://arxiv.org/abs/2611.00384)
  LinkedIn stack with AutoTorch for generating and migrating training pipelines and AutoResearch for architecture and training-configuration search. Validation hooks repair candidates before full-scale training. The paper reports completed generation and training in 92 of 115 runs, and a primary-metric gain on 28 of 100 production pipelines.

- **Validation-Gated ML Pipeline Synthesis with Expert-Grounded Self-Evolving Skills** (2026) - [Paper](https://arxiv.org/abs/2611.04180)
  EvoML uses orchestrator, executor, and curator agents to synthesize ML pipelines, advancing a phase only after structural, execution, and semantic checks, and writing recovered skills back into a library. The paper reports the best final model quality on all eight evaluation datasets.

### Search & Planning Methods

*Papers using tree search, MCTS, or structured planning for ML workflow optimization.*

- **AI Research Agents for Machine Learning** (2025) - [Paper](https://arxiv.org/abs/2507.02554) | [Code](https://github.com/facebookresearch/aira-dojo)  
  Formalizes AI research agents as search policies with operators. Compares Greedy, MCTS, and Evolutionary strategies.

- **AIRA_2: Overcoming Bottlenecks in AI Research Agents** (2026) - [Paper](https://arxiv.org/abs/2603.26499)
  Uses asynchronous multi-GPU workers, hidden consistent evaluation, and dynamic ReAct operators to scale MLE-bench-30 search.

- **AutoMind: Adaptive Knowledgeable Agent for Automated Data Science** (2025) - [Paper](https://arxiv.org/abs/2506.10974) | [Code](https://github.com/zjunlp/AutoMind)  
  Features curated expert knowledge base from 455 Kaggle competitions, agentic knowledgeable tree search, and self-adaptive coding strategy.

- **Can We Predict Before Executing Machine Learning Agents?** (ACL 2026) - [Paper](https://arxiv.org/abs/2601.05930) | [Code](https://github.com/zjunlp/predict-before-execute)
  FOREAGENT uses a Predict-then-Verify loop to prune expensive ML execution, accelerating convergence while improving outcomes.

- **I-MCTS: Enhancing Agentic AutoML via Introspective Monte Carlo Tree Search** (EACL 2026 Findings) - [Paper](https://arxiv.org/abs/2502.14693) | [Code](https://github.com/jokieleung/I-MCTS)  
  Introspective node expansion with hybrid LLM-estimated and actual performance rewards.

- **MLE-STAR: Machine Learning Engineering Agent via Search and Targeted Refinement** (2025) - [Paper](https://arxiv.org/abs/2506.15692) | [Blog](https://research.google/blog/mle-star-a-state-of-the-art-machine-learning-engineering-agents/)  
  Uses web search to retrieve models and targeted code block refinement via ablation studies.

- **ML-Master: Towards AI-for-AI via Integration of Exploration and Reasoning** (2025) - [Paper](https://arxiv.org/abs/2506.16499) | [Code](https://github.com/sjtu-sai-agents/ML-Master)
  Integrates exploration and reasoning with adaptive memory mechanism.

- **ML-Master 2.0: Toward Ultra-Long-Horizon Agentic Science** (2026) - [Paper](https://arxiv.org/abs/2601.10402) | [Code](https://github.com/sjtu-sai-agents/ML-Master)
  Hierarchical Cognitive Caching (HCC) for ultra-long-horizon ML engineering. Achieves 56.44% on MLE-bench via cognitive accumulation across 24-hour runs.

- **MARS: Modular Agent with Reflective Search for Automated AI Research** (2026) - [Paper](https://arxiv.org/abs/2602.02660)
  CAIR agent using budget-aware MCTS, a design-decompose-implement pipeline, and comparative reflective memory. Official MLE-bench entries are MARS at 56.00% and MARS+ at 62.67% Any Medal (24h).

- **Matryoshka Agent: Unfolding Sub-Agents for Long-Horizon Machine Learning Engineering** (2026) - [Paper](https://arxiv.org/abs/2607.25090)
  Hierarchical MLE agent in which an orchestrator keeps compact long-horizon state and sub-agents run solution attempts. The paper reports up to a 36.7% relative gain for a Qwen3-30B-Coder variant.

- **MLEvolve: A Self-Evolving Framework for Automated Machine Learning Algorithm Discovery** (2026) - [Paper](https://arxiv.org/abs/2606.06473) | [Code](https://github.com/InternScience/MLEvolve)
  Progressive Monte Carlo graph search with retrospective memory for end-to-end ML algorithm discovery. Official MLE-bench result: 61.33% Any Medal in 12 hours (Feb 2026).

- **PiML: Automated Machine Learning Workflow Optimization using LLM Agents** (AutoML 2025) - [Paper](https://openreview.net/forum?id=Nw1qBpsjZz)
  Persistent iterative framework with adaptive memory and systematic debugging.

- **Reasoning as Gradient: Scaling MLE Agents Beyond Tree Search** (2026) - [Paper](https://arxiv.org/abs/2603.01692) | [Code](https://github.com/microsoft/RD-Agent)
  Introduces Gome, which maps diagnostic reasoning, success memory, and multi-trace execution into a directed optimization process for MLE agents.

- **RF-Agent: Automated Reward Function Design via Language Agent Tree Search** (NeurIPS 2025) - [Paper](https://arxiv.org/abs/2602.23876) | [Code](https://github.com/deng-ai-lab/RF-Agent)
  Frames reward-function design as sequential decision-making with MCTS-guided language agents, showing gains across 17 low-level control tasks.

- **SELA: Tree-Search Enhanced LLM Agents for Automated Machine Learning** (2024) - [Paper](https://arxiv.org/abs/2410.17238) | [Code](https://github.com/FoundationAgents/MetaGPT/tree/main/metagpt/ext/sela)  
  Leverages MCTS to expand the search space with insight pools.

- **ScienceFlow: A long-horizon agent for ML research, scientific discovery and beyond** (2026) - [Paper](https://arxiv.org/abs/2608.14354)
  Organizes long-horizon research into recoverable executable states and allocates compute from validated progress. The paper reports 70.22% Any Medal on full MLE-bench in 24 hours.

- **MLE-World: Predicting Machine Learning Experiment Outcomes with a Learned World Model** (2026) - [Paper](https://arxiv.org/abs/2610.37175) | [Code](https://github.com/ko120/MLE_World)
  Fine-tunes a model to predict a candidate program's terminal output, errors, and validation score without running it, then uses that prediction to scale test-time search. On 17 MLE-bench Lite tasks, the paper reports up to 22.1% higher observed mean performance than the same agent without the world model, with less real execution.

- **AgentSSL: Can MLE Agents Leverage Unlabeled Data?** (NeurIPS 2026) - [Paper](https://arxiv.org/abs/2611.17323) | [Code](https://github.com/akanksha-sarkar/AgentSSL)
  Frames semi-supervised learning as program search for MLE agents. The paper reports that agents exceed the strongest human-engineered baselines in 8 of 12 settings by up to 21.8%, and that selecting a program with the agent's own feedback metric can drop performance by as much as 47%. It introduces ProgramSelectBench, with 16,977 agent-generated and human-engineered SSL programs.

- **AutoManifold: Agentic Design of Data Visualisation Algorithms via Manifold Embedding** (NeurIPS 2026) - [Paper](https://arxiv.org/abs/2611.13710) | [Code](https://github.com/buraksusam/AutoManifold_NeurIPS2026)
  Multi-agent pipeline that designs, implements, and revises manifold-embedding algorithms for user-specified structural priorities. The paper compares the generated algorithms with t-SNE, UMAP, and PaCMAP and reports that priority-conditioned synthesis can outperform those hand-designed methods.

- **MESH: Co-Evolving Beliefs and Solutions for Recursively Self-Improving Discovery** (2026) - [Paper](https://arxiv.org/abs/2612.00733)
  Search controller that keeps explicit hypotheses and spends the execution budget on beliefs that have produced measured improvements. On 19 tasks from MLGym and MLE-bench, the paper reports the best score on 17 of them against linear, tree, and graph search under the same workers and budgets.

- **Think Again: Self-challenging Interventions for Autonomous ML Research** (2026) - [Paper](https://arxiv.org/abs/2612.01040)
  Research harness that periodically forces an agent to implement an alternative architecture, then trains the edited program under a fixed budget. Across six ML research tasks, 108 runs, and 832 interventions, the paper reports more architectural exploration and a pooled probability of 0.72 that a treated run beats its matched control on best-so-far improvement.

- **AutoModelX: Long-Horizon AutoResearch for Industrial Machine Learning** (2026) - [Paper](https://arxiv.org/abs/2612.03221)
  Separates fast multi-expert proposal search from asynchronous staged verification, with diagnostic reflection and hierarchical memory. The paper reports beating a public fixed-time language-modelling baseline in under a third of the recorded rounds, a 68.0% training-time cut under an accuracy guardrail, and online advertising gains of 2.03% on a core metric plus 85.7% and 6.4% on an efficiency metric in two verticals.

### Domain-Specific Agentic ML

*Agentic systems tailored for specific ML domains.*

- **AlphaEvolve: A Coding Agent for Scientific and Algorithmic Discovery** (2025) - [Paper](https://arxiv.org/abs/2506.13131) | [Blog](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/)
  Google DeepMind's evolutionary coding agent pairing Gemini LLMs with automated evaluators. Discovered novel matrix multiplication algorithms and optimizes data center operations.

- **AgenticSciML: Collaborative Multi-Agent Systems for Emergent Discovery in Scientific ML** (2025) - [Paper](https://arxiv.org/abs/2511.07262)
  Specialized agents propose, critique, and refine SciML solutions.

- **AI-Driven Automation Can Become the Foundation of Next-Era Science of Science Research** (NeurIPS 2025 Position) - [Paper](https://openreview.net/forum?id=u0FB996GIH)  
  Position paper on AI automation for scientific discovery with multi-agent systems to simulate research societies.

- **ClimateAgent: Multi-Agent Orchestration for Complex Climate Data Science Workflows** (TMLR) - [Paper](https://openreview.net/forum?id=XLWvXNumGa)  
  Multi-agent framework for end-to-end climate data analytics with dynamic API awareness and self-correction.

- **The AI Cosmologist: Agentic System for Automated Data Analysis** (2025) - [Paper](https://arxiv.org/abs/2504.03424)  
  Automates cosmological data analysis from idea generation to research dissemination.

- **TS-Agent: Structured Agentic Workflows for Financial Time-Series Modeling** (2025) - [Paper](https://arxiv.org/abs/2508.13915)  
  Modular framework for financial forecasting with structured knowledge banks.

- **InternAgent-1.5: A Unified Agentic Framework for Long-Horizon Autonomous Scientific Discovery** (2026) - [Paper](https://arxiv.org/abs/2602.08990) | [Code](https://github.com/InternScience/SageAgent)
  Generation, verification, and evolution subsystems for extended discovery cycles, including autonomous design of methods for core machine learning problems.

- **A Multi-Agent Framework for Automated Machine Learning with Evidence-based Planning for Medical Image Analysis** (2026) - [Paper](https://arxiv.org/abs/2610.28410)
  MedicalMLOmni plans model choice from published results and runs parallel hyperparameter search for single- and multi-modal medical tasks. The paper reports the best score on 19 of 20 benchmarks, with backbone-matched controls attributing the gains to the framework.

- **TSFLab: A Self-Improving Agent-Agnostic Workbench for Time Series Forecasting Research** (2026) - [Paper](https://arxiv.org/abs/2610.40901) | [Code](https://github.com/D2I-Group/TSFLab)
  Shared tools that let coding agents reproduce, benchmark, and develop forecasting methods, and keep those resources maintained. The paper reports 20-163% higher task completion and 11-66% fewer fresh tokens per completed task than the baselines.

- **Gradient-Aware AI Agents for Autonomous Turbulence Model Discovery via Differentiable CFD** (2026) - [Paper](https://arxiv.org/abs/2611.16082)
  Agents propose closures, build differentiable training programs, and revise them from simulation outcomes and gradients. The paper reports that gradient-based training recovers reference coefficients that forward evaluation alone does not reach within the same budget, and that the agents discover analytical and neural closures with better agreement to the targeted statistics.

- **Agentic Orchestration of Hybrid Physics-Machine Learning Solvers for Periodic Wake Flows** (2026) - [Paper](https://arxiv.org/abs/2612.00642)
  An LLM proposes and revises orchestration settings for a hybrid wake solver from numerical diagnostics, without using the stored reference trajectory. At Reynolds numbers 100, 200, and 300, the paper reports median mean relative velocity errors of 0.042, 0.089, and 0.138 versus 0.383, 0.461, and 0.567 for accelerated-only integration.

- **Beyond Brute-Force AutoML: An AI-Driven Autonomous Method for Time-Series Model Discovery** (2026) - [Paper](https://arxiv.org/abs/2612.07372)
  Propose-execute-evaluate loop that edits one dataset-agnostic predict function and keeps a change only when a frozen holdout improves. On the M5 benchmark, the paper reports seasonal-naive WRMSSE falling from 0.807 to 0.542.

### LLM-Based ML Optimization

*Using LLMs for specific ML optimization tasks.*

- **Using Large Language Models for Hyperparameter Optimization** (2023) - [Paper](https://arxiv.org/abs/2312.04528)
  Iterative HPO via LLM prompting. Matches or outperforms Bayesian optimization in limited-budget settings.

- **ML-Agent: Reinforcing LLM Agents for Autonomous Machine Learning Engineering** (2025) - [Paper](https://arxiv.org/abs/2505.23723)
  Applies online reinforcement learning to train LLM agents for ML tasks with exploration-enriched fine-tuning and step-wise RL.

- **AceGRPO: Adaptive Curriculum Enhanced Group Relative Policy Optimization for Autonomous Machine Learning Engineering** (2026) - [Paper](https://arxiv.org/abs/2602.07906) | [Code](https://github.com/yuzhu-cai/AceGRPO)
  Reinforcement learning method for MLE agents using evolving execution traces and learnability-guided adaptive sampling.

- **Synthetic Sandbox for Training Machine Learning Engineering Agents** (2026) - [Paper](https://arxiv.org/abs/2604.04872)
  SandMLE generates micro-scale synthetic MLE environments to make on-policy trajectory-wise RL practical for ML engineering agents.

- **Frontis-MA1: Training an AI4AI Model towards Recursive Self-Improvement in Machine Learning Engineering** (2026) - [Paper](https://arxiv.org/abs/2607.28568) | [Code](https://github.com/FrontisAI/OpenRSI)
  Post-trains a 35B meta-evolution agent on OpenMLE with Draft, Improve, Debug, and Crossover operators. On MLE-Bench Lite (12h, one 12 GB RTX 4090), the paper reports medal average rising from 39.39% to 60.61% with OpenMLE-Evo, and 71.21% with OpenMLE-Evo-Max.

- **MLExpert: Towards a Generalist Agentic Model for Autonomous Machine Learning Engineering** (2026) - [Paper](https://arxiv.org/abs/2610.22344) | [Code](https://github.com/InternScience/MLExpert)
  Post-trains a 35B mixture-of-experts model with hierarchical agentic supervised fine-tuning and windowed interaction RL. On MLE-Bench Lite, the paper reports the base model's average medal rate rising from 37.9% to 72.7%.

- **MLToolBench: Learning Tool-Augmented Agents for Machine Learning Development** (2026) - [Paper](https://arxiv.org/abs/2609.36679)
  Trains agents to use diagnostic tools for data inspection, code verification, and experiment diagnosis. The paper reports in-domain success rising from 24.8% to 52.4% for Qwen3-8B and from 35.6% to 69.2% for Qwen3.5-35B-A3B.

- **Reward-rate Policy Gradient for Efficient Machine Learning Engineering Agents** (2026) - [Paper](https://arxiv.org/abs/2609.36393)
  Optimizes reward per unit time for MLE actions whose durations vary. On a Qwen3.5-4B self-improvement loop, the paper reports higher fixed-budget reward than vanilla RL on MLE-Bench and NanoGPT.

- **From Intent to Improvement: Agentic Dataset Search for Better Model Training** (2026) - [Paper](https://arxiv.org/abs/2610.39608) | [Code](https://github.com/nju-websoft/AgenticDS)
  AgenticDS turns a training-data request into a typed search plan, runs deterministic retrieval, and accepts a dataset only after provenance checks. On HuDS-Bench, the paper reports 25.7% higher NDCG@10 than the strongest dense-sparse hybrid, and the selected datasets give the best downstream accuracy in mathematics, code, and medicine.

- **Training LLM Agents to Automate LLM Post-Training with RSI-Dojo** (2026) - [Paper](https://arxiv.org/abs/2611.03698)
  Converts research artifacts into 281 executable post-training tasks and fine-tunes agents on filtered training trajectories. The paper reports that RSI-Dojo-35B-A3B raises its base model by 16.87 PostTrainBench points, to 29.95 on PostTrainBench and 53.29 on PostTrainBench-Lite.

- **CAAFE: Context-Aware Automated Feature Engineering** (NeurIPS 2024) - [Paper](https://arxiv.org/abs/2305.03403)
  LLM-driven automated feature engineering pipeline that generates and executes code for new features using dataset context.

- **LLM-FE: Automated Feature Engineering for Tabular Data with LLMs as Evolutionary Optimizers** (TMLR 2026) - [Paper](https://arxiv.org/abs/2503.14434) | [Code](https://github.com/nikhilsab/LLMFE)
  Combines evolutionary search with LLM reasoning to discover effective feature transformations. Outperforms CAAFE and other baselines on classification and regression benchmarks.

- **A Human-Centered Automated Machine Learning Agent with LLMs** (2025) - [Paper](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2025.1680845/full)
  LLM-driven agent enabling natural language interaction throughout the entire ML workflow with adaptive hyperparameter optimization.

- **Large Language Models as a Universal Searcher for Open-World Automated Machine Learning** (2026) - [Paper](https://arxiv.org/abs/2611.12791)
  NCode encodes architecture, training-hyperparameter, and data-ratio choices as one sequence so an LLM searcher can jointly optimize them without task-specific fine-tuning. The paper reports cross-modality transfer from a single vision domain, including a GenEval score of 0.91 for a jointly optimized billion-parameter diffusion transformer that required 896 GPU-days.

- **SKILLTIDE: Managing the Tencent Machine Learning Platform Agent with Evolving Skills** (2026) - [Paper](https://arxiv.org/abs/2612.04441)
  Evolves the skills of a production agent that runs training, evaluation, and deployment on Tencent's ML platform, using execution records as feedback. Over the latest three months of a six-month deployment, the paper reports skill-related task deficiencies falling from 15.29% to 3.05%, and deficiency-free tasks rising from 68.75% to 89.19%.

- **HyperInfraRSI: Evidence-Guided Optimization of Distributed Model Training** (2026) - [Paper](https://arxiv.org/abs/2612.05885)
  A planning agent proposes training-code and configuration changes, and a trial controller accepts a change only after numerical and timing checks. On Qwen3.5-9B, the paper reports model FLOPs utilization rising from 6.41% to 36.44% at fixed work on eight dies.

### Surveys

*Survey papers covering the agentic ML landscape.*

- **Large Language Models for Constructing and Optimizing Machine Learning Workflows: A Survey** (ACM TOSEM, 2025) - [Paper](https://dl.acm.org/doi/10.1145/3773084)
  First SE-oriented, stage-wise review of LLM-based ML workflow automation covering data/feature engineering, model selection, HPO, and evaluation.

- **Large Language Model-based Data Science Agent: A Survey** (2025) - [Paper](https://arxiv.org/abs/2508.02744)
  Comprehensive survey examining how LLM-agent systems automate end-to-end data science pipelines.

- **A Survey on Large Language Model-based Agents for Statistics and Data Science** (The American Statistician, 2025) - [Paper](https://www.tandfonline.com/doi/full/10.1080/00031305.2025.2561140)
  Overview of evolution, capabilities, and applications of LLM-based data agents for simplifying complex data tasks.

- **Agentic AI for Scientific Discovery: A Survey of Progress, Challenges, and Future Directions** (2025) - [Paper](https://arxiv.org/abs/2503.08979)
  Categorizes agentic systems for scientific discovery into autonomous and collaborative frameworks across chemistry, biology, and materials science.

- **From AI for Science to Agentic Science: A Survey on Autonomous Scientific Discovery** (2025) - [Paper](https://arxiv.org/abs/2508.14111)
  Domain-oriented review unifying process-oriented, autonomy-oriented, and mechanism-oriented perspectives on autonomous scientific discovery.

- **From Automation to Autonomy: A Survey on Large Language Models in Scientific Discovery** (2025) - [Paper](https://arxiv.org/abs/2505.13259)
  Analyzes LLM progression from discrete task-oriented functions to sophisticated multi-stage agentic workflows across six stages of the scientific method.

- **A Comprehensive Survey of Self-Evolving AI Agents** (2025) - [Paper](https://arxiv.org/abs/2508.07407) | [Code](https://github.com/ANative-Lab/Awesome-Self-Evolving-Agents)
  Survey on agent evolution techniques that automatically enhance agent systems, bridging foundation models with continuous adaptability.

### Foundation Models for ML

*Pre-trained models that enable rapid ML development.*

- **TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second** (ICLR 2023) - [Paper](https://arxiv.org/abs/2207.01848) | [Code](https://github.com/PriorLabs/TabPFN)  
  Prior-Data Fitted Network using in-context learning for instant tabular classification.

- **Unlocking the Full Potential of Data Science Requires Tabular Foundation Models, Agents, and Humans** (NeurIPS 2025 Position) - [Paper](https://openreview.net/forum?id=aXMPvmBAm5)  
  Position paper on collaborative systems integrating agents, tabular foundation models, and human experts for data science.

---

## Datasets & Benchmarks

*Benchmarks and datasets for evaluating agentic ML systems.*

| Benchmark | Description | Link |
|-----------|-------------|------|
| Agent^2 RL-Bench | Benchmark for agents that autonomously engineer RL post-training loops for foundation models. | [Paper](https://arxiv.org/abs/2604.10547) \| [GitHub](https://github.com/microsoft/RD-Agent/blob/main/rdagent/scenarios/rl/autorl_bench/README.md) |
| Ambig-DS | Diagnostic suites for target and objective ambiguity in data-science agents. | [Paper](https://arxiv.org/abs/2605.09698) \| [Data](https://huggingface.co/datasets/anonymous222bit/Ambig-DS-T) |
| Auto-Research Arena | Nine-target benchmark for autonomous research on language-model pretraining. | [Paper](https://arxiv.org/abs/2610.35866) \| [GitHub](https://github.com/Auto-Research-Arena/auto-research-arena) |
| AutoML-Agent Benchmark | 18 diverse datasets across tabular, CV, NLP, time-series, and graph tasks. | [Paper](https://openreview.net/forum?id=p1UBWkOvZm) |
| AutoRSE | Six industrial recommendation tasks for agents that improve recommender models. | [Paper](https://arxiv.org/abs/2610.37228) \| [GitHub](https://github.com/Ray-Tiann/AutoRSE) |
| BioXArena-Pro | 64 research-level biomedical modelling tasks for autonomous ML agents. | [Paper](https://arxiv.org/abs/2611.13994) \| [GitHub](https://github.com/mbzuai-ai4bio/BioXArena-Pro) \| [Data](https://huggingface.co/datasets/mbzuai-ai4bio/BioXArena-Pro-Public) |
| CastWorld | 25 datasets across 8 domains and a 49-tool harness for agentic time-series forecasting. | [Paper](https://arxiv.org/abs/2611.15262) \| [GitHub](https://github.com/CastWorld-Bench/CastWorld) |
| CausalDS | Synthetic causal scenes for tool-using data-science agents, including abstention tasks. | [Paper](https://arxiv.org/abs/2607.08093) \| [GitHub](https://github.com/andleb/causalds) |
| CompressionBench | Coding-agent tasks that compress an LLM under a storage limit and return runnable inference code. | [Paper](https://arxiv.org/abs/2611.06858) \| [GitHub](https://github.com/Infini-AI-Lab/Compression-Bench) |
| Continual AutoResearch | Matched task streams for testing whether ML research agents reuse experience across problems. | [Paper](https://arxiv.org/abs/2611.05108) |
| DataSciBench | Comprehensive data science benchmark with TFC framework for LLM evaluation. | [Paper](https://arxiv.org/abs/2502.13897) \| [GitHub](https://github.com/THUDM/DataSciBench) |
| DeltaML-Bench | 48 repository tasks that ask agents to improve published ML baselines. | [Paper](https://arxiv.org/abs/2608.19653) \| [GitHub](https://github.com/AlgorithmicResearchGroup/deltaml-bench-vivaria) |
| DogmaBench | 46 biomolecular research tasks across DNA, RNA, protein, and cross-modal complexes for AI agents. | [Paper](https://arxiv.org/abs/2612.40388) \| [GitHub](https://github.com/SEEK-Bio/DogmaBench) \| [Data](https://huggingface.co/datasets/SEEK-Bio/DogmaBench) \| [Project](https://dogmabench.com/) |
| DS-1000 | 1,000 data science code generation problems from StackOverflow across 7 libraries. | [Paper](https://arxiv.org/abs/2211.11501) |
| DSAgentBench | 275 real-computer tasks covering end-to-end data-science workflows. | [Paper](https://arxiv.org/abs/2608.10366) \| [GitHub](https://github.com/vis-nlp/DSAgentBench) |
| DSGym | Modular task suite and execution environment for evaluating and training data science agents. | [Paper](https://arxiv.org/abs/2601.16344) \| [GitHub](https://github.com/fannie1208/DSGym) |
| FantasticML | 48 expert-verified frontier ML research tasks for coding agents, with FanML-Alchemy for predicting performance without a full run. | [Paper](https://arxiv.org/abs/2612.03329) \| [GitHub](https://github.com/imbernoulli/fantastic-ml) \| [Project](https://fantastic-ml.com) |
| FML-bench | 18 fundamental ML research tasks with process-level metrics for agent search dynamics. | [Paper](https://arxiv.org/abs/2605.17373) \| [GitHub](https://github.com/qrzou/FML-bench) |
| GAIA | General AI Assistants benchmark testing real-world reasoning and tool use. | [Paper](https://arxiv.org/abs/2311.12983) |
| HuDS-Bench | 200 dataset-search queries with graded judgments for training-data agents. | [Paper](https://arxiv.org/abs/2610.39608) \| [GitHub](https://github.com/nju-websoft/AgenticDS) |
| LMR-BENCH | Benchmark tasking agents with reproducing functions from NLP research papers. | [Paper](https://aclanthology.org/2025.emnlp-main.314/) |
| MLE-bench | Kaggle-based benchmark for ML engineering agents by OpenAI. 75 competitions. | [Paper](https://arxiv.org/abs/2410.07095) \| [GitHub](https://github.com/openai/mle-bench) |
| MLE-Dojo | Gym-style RL environment built on MLE-bench with 200+ Kaggle competitions for agent training. | [Paper](https://arxiv.org/abs/2505.07782) |
| MLE-InsightBench | 160 Kaggle competitions for studying insight reuse in agentic MLE systems. | [Paper](https://arxiv.org/abs/2610.04927) |
| MLE-Smith | Automated pipeline for generating competition-style MLE challenges from raw datasets. | [Paper](https://arxiv.org/abs/2510.07307) |
| MLAgentBench | Benchmark for LLM agents on ML experimentation tasks. | [Paper](https://openreview.net/forum?id=1Fs1LvjYQW) |
| MLR-Bench | Open-ended ML research benchmark with 201 tasks from major ML conferences. | [Paper](https://arxiv.org/abs/2505.19955) |
| PostTrainBench | Agents post-train a base LLM for 10 hours on one H100, with no prescribed strategy. | [Paper](https://arxiv.org/abs/2603.08640) \| [GitHub](https://github.com/aisa-group/PostTrainBench) |
| ProgramSelectBench | 16,977 agent-generated and human-engineered semi-supervised learning programs. | [Paper](https://arxiv.org/abs/2611.17323) \| [Data](https://huggingface.co/datasets/ethan-y-lin/ProgramSelectBench) |
| RECLAIM | 100 NeurIPS 2025 papers for reproducing a pre-specified machine learning claim. | [Paper](https://arxiv.org/abs/2609.28850) |
| Repo2ReproduceBench | 25 tasks that ask an agent to reproduce a paper-reported ML result from the paper and its official repository. | [Paper](https://arxiv.org/abs/2612.07445) \| [GitHub](https://github.com/AMD-AGI/Repo2Reproduce) |
| ReproBridge-Bench | 1,029 reproduction tasks from 387 experiments across 36 machine learning papers. | [Paper](https://arxiv.org/abs/2611.08452) \| [Project](https://wyyyb.github.io/reprobridge_website/) |
| RSI-Dojo | 281 executable post-training environments for teaching agents to train models. | [Paper](https://arxiv.org/abs/2611.03698) |

---

## MLE-bench Leaderboard

*Top-performing agents on [MLE-bench](https://github.com/openai/mle-bench) (75 Kaggle competitions, ICLR 2025 Oral). Scored by "Any Medal %" — percentage of competitions earning at least a bronze medal. Agents run on 36 vCPUs, 440GB RAM, and one 24GB A10 GPU. Official leaderboard submissions have been paused since April 24, 2026 while OpenAI develops an improved comparability process. Medal rates reported by later papers are not official leaderboard entries unless they appear in this table.*

| Rank | Agent | LLM | All (%) | Hours | Date |
|------|-------|-----|---------|-------|------|
| 1 | Famou-Agent 2.0 | Gemini-3-Pro-Preview | 64.44 | 24 | Feb 2026 |
| 2 | AIBuildAI | Claude-Opus-4.6 | 63.11 | 24 | Mar 2026 |
| 3 | CAIR MARS+ | Gemini-3-Pro-Preview | 62.67 | 24 | Feb 2026 |
| 4 | MLEvolve | Gemini-3-Pro-Preview | 61.33 | 12 | Feb 2026 |
| 5 | PiEvolve (Fractal AI) | Gemini-3-Pro-Preview | 61.33 | 24 | Jan 2026 |
| 6 | Famou-Agent 2.0 | Gemini-2.5-Pro | 59.56 | 24 | Dec 2025 |
| 7 | ML-Master 2.0 (SJTU) | DeepSeek-V3.2-Speciale | 56.44 | 24 | Dec 2025 |
| 8 | CAIR MARS | Gemini-3-Pro-Preview | 56.00 | 24 | Jan 2026 |
| 9 | PiEvolve (Fractal AI) | Gemini-3-Pro-Preview | 52.00 | 12 | Jan 2026 |
| 10 | Leeroo | Gemini-3-Pro-Preview | 50.67 | 24 | Dec 2025 |
| 11 | Thesis | gpt-5-codex | 48.44 | 24 | Nov 2025 |
| 12 | CAIR MLE-STAR-Pro-1.5 | Gemini-2.5-Pro | 44.00 | 24 | Nov 2025 |
| 13 | Famou-Agent | Gemini-2.5-Pro | 43.56 | 24 | Oct 2025 |
| 14 | Operand ensemble | gpt-5 + multi-model | 39.56 | 24 | Oct 2025 |
| 15 | CAIR MLE-STAR-Pro-1.0 | Gemini-2.5-Pro | 38.67 | 12 | Nov 2025 |
| 16 | InternAgent | DeepSeek-R1 | 36.44 | 12 | Sep 2025 |
| 17 | R&D-Agent | gpt-5 | 35.11 | 12 | Sep 2025 |
| 18 | Neo multi-agent | Undisclosed | 34.22 | 36 | Jul 2025 |
| 19 | AIRA-dojo (Meta) | o3 | 31.60 | 24 | May 2025 |
| 20 | R&D-Agent | o3 + GPT-4.1 | 30.22 | 24 | Aug 2025 |

*Top score improved from 16.9% (Oct 2024) to 64.4% (Feb 2026) — a ~3.8x improvement in 16 months. See [MLE-bench README](https://github.com/openai/mle-bench) for the full leaderboard with per-difficulty breakdowns and grading reports.*

---

## Related Resources

*Curated reading lists and paper collections on agentic ML.*

| Resource | Description | Stars |
|----------|-------------|-------|
| [LLM4AutoML](https://github.com/t-harden/LLM4AutoML) | Curated list of papers on using LLMs for AutoML. | ![GitHub stars](https://img.shields.io/github/stars/t-harden/LLM4AutoML?style=flat-square) |
| [LLM-Based Data Science Agent Reading List](https://github.com/Stephen-SMJ/Reading-List-of-LLM-Based-Data-Science-Agent) | Reading list of papers on LLM-based data science agents. | ![GitHub stars](https://img.shields.io/github/stars/Stephen-SMJ/Reading-List-of-LLM-Based-Data-Science-Agent?style=flat-square) |
| [ai-agent-papers](https://github.com/masamasa59/ai-agent-papers) | Biweekly-updated collection of AI agent research papers. | ![GitHub stars](https://img.shields.io/github/stars/masamasa59/ai-agent-papers?style=flat-square) |
| [Awesome-Self-Evolving-Agents](https://github.com/ANative-Lab/Awesome-Self-Evolving-Agents) | Survey and paper list on self-evolving AI agents bridging foundation models and lifelong systems. | ![GitHub stars](https://img.shields.io/github/stars/ANative-Lab/Awesome-Self-Evolving-Agents?style=flat-square) |
| [Awesome-Agent-Papers](https://github.com/luo-junyu/Awesome-Agent-Papers) | Up-to-date survey on LLM agent methodology, applications, and challenges. | ![GitHub stars](https://img.shields.io/github/stars/luo-junyu/Awesome-Agent-Papers?style=flat-square) |

---

## Contributing

Contributions are welcome! To add a project or paper, simply [open an issue](../../issues) or submit a PR.

When proposing additions, include a short note on which inclusion criteria the item satisfies and link the strongest supporting evidence (paper/repo/benchmark/blog).

---

## License

[![CC0](https://licensebuttons.net/p/zero/1.0/88x31.png)](https://creativecommons.org/publicdomain/zero/1.0/)

To the extent possible under law, the authors have waived all copyright and related rights to this work.
