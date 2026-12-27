# Gruhesh Sri Sai Karthik Kurra

MSc Computing (AI and Machine Learning) · <a href="https://www.imperial.ac.uk/computing">Imperial College London</a><br/>
NLP · NLP with reinforcement learning · new LLM architectures<br/><br/>
<a href="mailto:gk326@ic.ac.uk"><img src="assets/icons/email.svg" width="36" height="36" alt="Email" title="Email" /></a> <a href="https://gruheshkurra.com/assets/Resume.pdf"><img src="assets/icons/cv.svg" width="36" height="36" alt="CV" title="CV" /></a> <a href="https://scholar.google.com/citations?user=dwY966oAAAAJ"><img src="assets/icons/scholar.svg" width="36" height="36" alt="Google Scholar" title="Google Scholar" /></a> <a href="https://orcid.org/0009-0002-0558-2882"><img src="assets/icons/orcid.svg" width="36" height="36" alt="ORCID" title="ORCID" /></a> <a href="https://www.linkedin.com/in/gruheshkurra/"><img src="assets/icons/linkedin.svg" width="36" height="36" alt="LinkedIn" title="LinkedIn" /></a> <a href="https://blogs.gruheshkurra.com"><img src="assets/icons/blog.svg" width="36" height="36" alt="Blog" title="Blog" /></a><br/>
<a href="https://gruheshkurra.com">gruheshkurra.com</a>

I'm an MSc student at Imperial College London working on **language models**. My main interests are:

- **Language representation and generation.** How models build the meaning of words and sentences, and how they generate text.
- **Reinforcement learning for language models.** Training language models with rewards and feedback, not only next-token prediction.
- **New LLM architectures.** Finding new ways for LLMs to work, not only scaling the ones we have.

I test each idea against strong baselines, pre-register my experiments, and publish negative results when that's what I find.

I'm looking for funded PhD positions in NLP and language models, and for NLP research roles, from October 2027.

## Start here

| Repository | What it is |
|---|---|
| [MANCE-NLP](https://github.com/GruheshKurra/MANCE-NLP) | *Published paper.* Character-level word representations. Seeded re-implementation of my IEEE paper, with configs and per-run results |
| [nanoJev](https://github.com/GruheshKurra/nanojev) | *NLP research.* I trained a 17M-parameter encoder from scratch and tested how pretraining affects decision accuracy and written rule following. |
| [bit-index-encoding-research-](https://github.com/GruheshKurra/bit-index-encoding-research-) | *Preprint.* BIE: a compact storage format for pruned neural network weights, with kernels and a full evaluation |
| [radar_deepfake](https://github.com/GruheshKurra/radar_deepfake) | *Conference paper.* Code, checkpoint and data audit for my IEEE NEPCON 2026 paper |
| [awesome-ai-roadmaps](https://github.com/GruheshKurra/awesome-ai-roadmaps) | *Open-source learning resource.* Free roadmaps for learning AI from YouTube videos and GitHub repos, in order ([site](https://gruheshkurra.github.io/awesome-ai-roadmaps/)) |

## Publications

<table>
<tr>
<td width="200" valign="top"><img src="assets/projects/thumb-mance.svg" width="190" alt="" /></td>
<td valign="top"><b><a href="https://ieeexplore.ieee.org/document/11580466">Morphology-Aware Nested Character Embeddings for Word Representation</a></b><br/><b>Gruhesh Sri Sai Karthik Kurra</b>, Chandanasree Moparthi, Prathipati Manish Chowdary, Pavan Kumar Pagadala<br/><i>IEEE ICCCMLA 2025 · Published in IEEE Xplore</i><br/>A character-level Transformer builds every word from its characters. Related forms share part of their representation, and unseen words still get a vector. In a seeded re-implementation (MANCE over 3 seeds, the baseline over 1) it beats word embeddings by 14.9 F1 points on German NER (63.0 vs 48.2) and is on par on English topic classification.<br/><a href="https://ieeexplore.ieee.org/document/11580466">Paper</a> · <a href="https://github.com/GruheshKurra/MANCE-NLP">Code</a> · <a href="https://github.com/GruheshKurra/MANCE-NLP/blob/main/experiments/RESULTS.md">Results</a>
<br/>
<img src="assets/projects/mance-results.svg" width="100%" alt="MANCE against a word-embedding baseline on AG News, DBpedia and GermEval 2014" />
</td>
</tr>
<tr>
<td width="200" valign="top"><img src="assets/projects/thumb-dualstream.svg" width="190" alt="" /></td>
<td valign="top"><b><a href="https://github.com/GruheshKurra/radar_deepfake">Dual-Stream Artifact Detection with Iterative Evidence Refinement for Frame-Level Deepfake Recognition</a></b><br/><b>Gruhesh Sri Sai Karthik Kurra</b>, Pavan Kumar Pagadala, Malathy Batumalay, Veda Boddapati<br/><i>IEEE NEPCON 2026 · Presented 12 December 2026</i><br/>A ViT-Small model with an edge stream for blending boundaries and a frequency stream for generator fingerprints, fused by iterative cross-attention. An audit found that 97.3% of WildDeepfake test frames came from videos also used in training. The main result is 96.3% AUC on a video-disjoint subset of 5,680 frames (87.1% on Celeb-DF), from a single training run.<br/><a href="https://github.com/GruheshKurra/radar_deepfake">Code</a> · <a href="https://www.kaggle.com/datasets/gruheshkurra/radar-deepfake-frames">Dataset</a> · <a href="certificates/nepcon-2026-presentation.jpg">Certificate</a></td>
</tr>
<tr>
<td width="200" valign="top"><img src="assets/projects/thumb-prism.svg" width="190" alt="" /></td>
<td valign="top"><b><a href="https://doi.org/10.5281/zenodo.24345495">Prism Tuning: Repulsion-Trained Seed Embeddings in a Frozen Transformer for Non-Redundant Generation</a></b><br/><b>Gruhesh Sri Sai Karthik Kurra</b><br/><i>Zenodo preprint · 18 November 2026 · Restricted files</i><br/>I proposed adding a different learned vector to each copy of a prompt so a frozen Transformer could generate several answers in one pass. The proposed loss pushes the hidden representations apart. The preprint describes the method without testing it.<br/><a href="https://doi.org/10.5281/zenodo.24345495">Zenodo record</a> · <a href="#research-projects">Follow-up experiment</a></td>
</tr>
<tr>
<td width="200" valign="top"><img src="assets/projects/thumb-bie.svg" width="190" alt="" /></td>
<td valign="top"><b><a href="https://doi.org/10.5281/zenodo.17217217">BIE: Bit-Index Encoding of Sparse Neural Network Weights</a></b><br/><b>Gruhesh Sri Sai Karthik Kurra</b><br/><i>Zenodo preprint · Version 2, October 2026</i><br/>A storage format for pruned weights. The gaps between non-zeros are Golomb-Rice coded and the values are 8-bit codes stored as bitplanes. At 95% sparsity it is 44.5× smaller than float32 at 0.6% error, against 25.7× for CSR with the same values. Below about 50% sparsity it is no smaller than dense int8. These are storage and reconstruction results; I have not shown a smaller model that keeps its accuracy.<br/><a href="https://doi.org/10.5281/zenodo.17217217">Paper</a> · <a href="https://github.com/GruheshKurra/bit-index-encoding-research-">Code</a> · <a href="https://github.com/GruheshKurra/bit-index-encoding-research-/blob/main/experiments/RESULTS.md">Results</a></td>
</tr>
</table>

## Research projects

**Prism-MCL: steering a frozen LLM to different answers** · *completed, null result*<br/>
I replaced the proposed repulsion loss with multiple-choice learning. On Qwen2.5-0.5B-Instruct, I compared learned input prefixes and attention seeds with LoRA against tuned min-p sampling. Across 126 prompts from 42 held-out categories, no variant significantly improved answer diversity at matched accuracy. The training data contained about 2.5 valid answer types per 16 attempts, which may have limited the gains. A separate 3B pilot stopped before held-out evaluation.

<img src="assets/projects/prism-mcl-ci.svg" width="720" alt="Both Prism-MCL variants have 95% confidence intervals that include zero" />

**[nanoJev](https://github.com/GruheshKurra/nanojev) · A 17M-parameter text encoder trained from scratch**<br/>
I pretrained nanoJev on **1 billion tokens**. On 600 Typed Decisions validation questions, agreement with the teacher rose from **59.6% to 70.3%**. Each dot is one fine-tuning run. The horizontal marks show the mean across three seeds.

<img src="https://raw.githubusercontent.com/GruheshKurra/nanojev/main/benchmarks/agreement.png" width="720" alt="Mean agreement rose from 59.6% without pretraining to 70.3% at 1B tokens. Ettin-17M reached 76.9%." />

I then changed a written rule while keeping the facts fixed. With the original wording, nanoJev got **50.2%** of individual decisions right but only **1.1%** of pairs. In a separate experiment with one seed, training directly on rules gave **9.75%** pair accuracy on 120 development groups after 20 epochs.

[Architecture and experiments](https://blogs.gruheshkurra.com/nlp/nanojev/) · [All 18 runs](https://github.com/GruheshKurra/nanojev/blob/main/benchmarks/validation.csv) · [Rule training by epoch](https://github.com/GruheshKurra/nanojev/blob/main/benchmarks/rule-pairs.png)

**OrbitOps: reliability for satellite onboard AI** · *first place, Global Challenge Lab 2026*<br/>
In Imperial's 14-day Global Challenge Lab, with over 1,000 students, my five-person team designed fault injection before launch, known-answer probes in orbit to catch silent degradation, and rollback to a clean copy of the model. I led the AI work and technical strategy.

## Open-source education

**[Awesome AI Roadmaps](https://gruheshkurra.github.io/awesome-ai-roadmaps/)** · [GitHub repository](https://github.com/GruheshKurra/awesome-ai-roadmaps)<br/>
I organised free videos and code repositories into 45 learning paths. You can follow the lessons in order, try the code and track your progress on the website.

## Experience and education

<table>
<tr>
<td width="120" valign="top"><sub>2026 – 2027</sub></td>
<td width="64" valign="top"><img src="assets/org-logos/imperial-tile.png" width="48" alt="" /></td>
<td valign="top"><b>MSc Computing (Artificial Intelligence and Machine Learning)</b><br/>Imperial College London<br/>Autumn modules: Machine Learning, Mathematics for Machine Learning, Reinforcement Learning, Computer Vision. Selected coursework (not final module grades):
<ul>
<li>Predicting 2020 house prices from 1990 data under distribution shift: MLP from scratch, moment matching, fine-tuning, and cross-attention to the 1990 records with LoRA (group of four, 99%)</li>
<li>"Kryptonite-3.0 Is Solvable": a conference-style coursework report testing a mock paper's claims with polynomial features, small MLPs, learning curves and LoRA adaptation (group of four, first author, 97%)</li>
<li>Neural network library in NumPy (layers, backpropagation, training loop) and a PyTorch regressor (group, 100%)</li>
<li>Stereo vision: SIFT matching, RANSAC fundamental matrix, rectification and SGBM disparity to measure real distances (individual, 100%)</li>
<li>Reinforcement learning: MDPs, dynamic programming, Monte Carlo and temporal-difference methods (individual, 100%)</li>
</ul></td>
</tr>
<tr>
<td width="120" valign="top"><sub>Oct – Nov 2025</sub></td>
<td width="64" valign="top"><img src="assets/org-logos/infoajax-square.png" width="48" alt="" /></td>
<td valign="top"><b>AI Integration Engineer</b><br/>InfoAjax Consulting · remote<br/>Built a proof-of-concept browser agent that acts on screenshots, using models on Azure AI Foundry, and a React and FastAPI console to watch agents live.</td>
</tr>
<tr>
<td width="120" valign="top"><sub>Dec 2024 – Jun 2025</sub></td>
<td width="64" valign="top"><img src="assets/org-logos/iiith-favicon.png" width="48" alt="" /></td>
<td valign="top"><b>Research Intern</b><br/>IIIT Hyderabad<br/>Designed a document translation system for English, Hindi, Telugu and German that keeps the original layout, using Vision Transformer layout detection, font detection, colour extraction and Tesseract OCR. Demonstrated it at the institute's research expo (<a href="https://youtu.be/rcvSuBcBjyg">demo</a>).</td>
</tr>
<tr>
<td width="120" valign="top"><sub>Oct 2024 – Jun 2025</sub></td>
<td width="64" valign="top"><img src="assets/org-logos/infoajax-square.png" width="48" alt="" /></td>
<td valign="top"><b>Software Engineer (freelance)</b><br/>InfoAjax Consulting · remote<br/>Built REST APIs in WSO2 Micro Integrator linking the service-desk, billing and inventory systems of a Philippine telecoms company, and supported them in production.</td>
</tr>
<tr>
<td width="120" valign="top"><sub>2024</sub></td>
<td width="64" valign="top"><img src="assets/org-logos/ihub.png" width="48" alt="" /></td>
<td valign="top"><b>Machine learning programme (six months)</b><br/>iHub-Data, IIIT Hyderabad</td>
</tr>
<tr>
<td width="120" valign="top"><sub>2021 – 2025</sub></td>
<td width="64" valign="top"><img src="assets/org-logos/kl-university.svg" width="48" alt="" /></td>
<td valign="top"><b>B.Tech Computer Science and Engineering</b><br/>KL University, Hyderabad · CGPA 9.72 / 10</td>
</tr>
</table>

## News

- **Dec 2026:** Presented Dual-Stream at IEEE NEPCON 2026.
- **Dec 2026:** Published [nanoJev](https://github.com/GruheshKurra/nanojev), including the pretraining results and written-rule experiments.
- **Nov 2026:** Added my [Prism Tuning preprint](https://doi.org/10.5281/zenodo.24345495) to Zenodo.
- **Oct 2026:** Tested a redesigned Prism Tuning in pre-registered GPU experiments. No significant gain, and I have a hypothesis why.
- **Oct 2026:** Version 2 of [BIE](https://doi.org/10.5281/zenodo.17217217) on Zenodo, with a new storage format and a full measured evaluation.
- **Sep 2026:** Started the MSc in Computing (AI and Machine Learning) at Imperial College London.
- **Jul 2026:** My team won **first place** at Imperial's Global Challenge Lab, a 14-day sprint with over 1,000 students.
- **2025:** MANCE published at IEEE ICCCMLA 2025 (IEEE Xplore).

## Skills

**Core:** Python, PyTorch, Hugging Face Transformers, NumPy, scikit-learn, pandas, LoRA, Transformers, character-level representations, Vision Transformers, OpenCV, Tesseract OCR, experiment design and pre-registration, data-leakage audits, SQL, FastAPI, Docker, Git, Linux and Bash

<table>
<tr><td><b>From MSc coursework</b></td><td>Reinforcement learning (MDPs, DP, Monte Carlo, TD), cross-attention, distribution shift and fine-tuning, backpropagation from scratch, cross-validation and learning curves, stereo vision and epipolar geometry, SIFT and RANSAC</td></tr>
<tr><td><b>Languages</b></td><td>Python, JavaScript, TypeScript, Swift, Java, C, C++, R, SQL, PHP, HTML, CSS, Shell</td></tr>
<tr><td><b>AI / ML frameworks</b></td><td>PyTorch, TensorFlow, Hugging Face, LangChain, LlamaIndex, scikit-learn, PyTorch Geometric, Gradio, Streamlit, UMAP</td></tr>
<tr><td><b>AI / ML areas</b></td><td>LLM optimisation, SLM fine-tuning, RAG, prompt engineering, Transformers, attention mechanisms, GANs, VAEs, diffusion models, GNNs, on-device AI, deepfake detection, quantisation, pruning, distillation, model deployment, dataset creation, distributed training, privacy-preserving AI, voice assistants, API integration</td></tr>
<tr><td><b>Computer vision</b></td><td>Vision Transformer, EfficientNet, CLIP, OpenCV, MediaPipe, Tesseract, OCR, document analysis</td></tr>
<tr><td><b>iOS / mobile</b></td><td>Swift, SwiftUI, Core ML, Vision framework, AVFoundation, Core Data, Metal MPS, on-device inference</td></tr>
<tr><td><b>Web and backend</b></td><td>React, Next.js, React Native, FastAPI, Node.js, Express, Tailwind CSS, Vite, WebSocket, REST APIs</td></tr>
<tr><td><b>Cloud and DevOps</b></td><td>AWS, Azure OpenAI, Azure AD, Google Cloud, Docker, Vercel, WSO2, CI/CD, Git, GitLab, serverless</td></tr>
<tr><td><b>Data</b></td><td>PostgreSQL, MySQL, MongoDB, Redis, Firebase, Supabase, pandas, NumPy, Matplotlib, FAISS, synthetic data</td></tr>
</table>

## Awards and service

- **First place**, Global Challenge Lab, Imperial College London, 2026
- **First place**, University Webathon, KL University, 2022
- **Technical Lead**, Student Activity Council, KL University, 2023 to 2025: mentored 20+ students and ran workshops for 100+
- Hackathon mentor, Anurag University, Hyderabad

## Certificates

**Awards and conference**

<table>
<tr><td width="25%" valign="top" align="center"><a href="certificates/nepcon-2026-presentation.jpg"><img src="certificates/nepcon-2026-presentation.jpg" width="170" alt="Certificate of Presentation, IEEE NEPCON 2026" /></a><br/><sub><b>Certificate of Presentation, IEEE NEPCON 2026</b><br/>IEEE Nepal Section · Dec 2026</sub></td><td width="25%" valign="top" align="center"><a href="certificates/global-challenge-lab-2026.jpg"><img src="certificates/global-challenge-lab-2026.jpg" width="170" alt="Global Challenge Lab 2026, 1st place" /></a><br/><sub><b>Global Challenge Lab 2026, 1st place</b><br/>Imperial College London · 2026</sub></td></tr>
</table>

**Professional certifications**

<table>
<tr><td width="25%" valign="top" align="center"><a href="certificates/oracle-genai.jpg"><img src="certificates/oracle-genai.jpg" width="170" alt="Oracle Cloud Infrastructure Generative AI Professional" /></a><br/><sub><b>Oracle Cloud Infrastructure Generative AI Professional</b><br/>Oracle · 2024</sub></td><td width="25%" valign="top" align="center"><a href="certificates/tensorflow-developer.jpg"><img src="certificates/tensorflow-developer.jpg" width="170" alt="TensorFlow Developer Certificate" /></a><br/><sub><b>TensorFlow Developer Certificate</b><br/>Google · 2024</sub></td><td width="25%" valign="top" align="center"><a href="certificates/wso2-mi-developer.jpg"><img src="certificates/wso2-mi-developer.jpg" width="170" alt="WSO2 Certified Micro Integrator Developer, V4" /></a><br/><sub><b>WSO2 Certified Micro Integrator Developer, V4</b><br/>WSO2 · 2025</sub></td><td width="25%" valign="top" align="center"><a href="certificates/wso2-mi-practitioner.jpg"><img src="certificates/wso2-mi-practitioner.jpg" width="170" alt="WSO2 Certified Micro Integrator Practitioner, V4" /></a><br/><sub><b>WSO2 Certified Micro Integrator Practitioner, V4</b><br/>WSO2 · 2025</sub></td></tr>
<tr><td width="25%" valign="top" align="center"><a href="certificates/redhat-developer.jpg"><img src="certificates/redhat-developer.jpg" width="170" alt="Red Hat Certified Enterprise Application Developer" /></a><br/><sub><b>Red Hat Certified Enterprise Application Developer</b><br/>Red Hat · 2024</sub></td><td width="25%" valign="top" align="center"><a href="certificates/oracle-architect.jpg"><img src="certificates/oracle-architect.jpg" width="170" alt="Oracle Cloud Infrastructure Architect Associate" /></a><br/><sub><b>Oracle Cloud Infrastructure Architect Associate</b><br/>Oracle · 2023</sub></td><td width="25%" valign="top" align="center"><a href="certificates/oracle-database.jpg"><img src="certificates/oracle-database.jpg" width="170" alt="Oracle Database Certificate" /></a><br/><sub><b>Oracle Database Certificate</b><br/>Oracle · 2023</sub></td><td width="25%" valign="top" align="center"><a href="certificates/aws-solutions-architect.jpg"><img src="certificates/aws-solutions-architect.jpg" width="170" alt="AWS Certified Solutions Architect, Associate" /></a><br/><sub><b>AWS Certified Solutions Architect, Associate</b><br/>AWS · 2023 · expired Oct 2026</sub></td></tr>
<tr><td width="25%" valign="top" align="center"><a href="certificates/aws-cloud-practitioner.jpg"><img src="certificates/aws-cloud-practitioner.jpg" width="170" alt="AWS Certified Cloud Practitioner" /></a><br/><sub><b>AWS Certified Cloud Practitioner</b><br/>AWS · 2023 · expired May 2026</sub></td><td width="25%" valign="top" align="center"><a href="certificates/automation-anywhere.jpg"><img src="certificates/automation-anywhere.jpg" width="170" alt="Certified Advanced Automation Professional" /></a><br/><sub><b>Certified Advanced Automation Professional</b><br/>Automation Anywhere · 2024 · expired Sep 2026</sub></td></tr>
</table>

**Training and courses**

<table>
<tr><td width="25%" valign="top" align="center"><a href="certificates/iiit-training.jpg"><img src="certificates/iiit-training.jpg" width="170" alt="IIIT Hyderabad 6-Month AI/ML Training" /></a><br/><sub><b>IIIT Hyderabad 6-Month AI/ML Training</b><br/>IIIT Hyderabad · 2024</sub></td><td width="25%" valign="top" align="center"><a href="certificates/visuara-llms.jpg"><img src="certificates/visuara-llms.jpg" width="170" alt="Build Large Language Models From Scratch" /></a><br/><sub><b>Build Large Language Models From Scratch</b><br/>Visuara · 2024</sub></td><td width="25%" valign="top" align="center"><a href="certificates/hf-mcp-unit1.jpg"><img src="certificates/hf-mcp-unit1.jpg" width="170" alt="Hugging Face MCP, Unit 1" /></a><br/><sub><b>Hugging Face MCP, Unit 1</b><br/>Hugging Face · 2024</sub></td><td width="25%" valign="top" align="center"><a href="certificates/hf-mcp-unit3.jpg"><img src="certificates/hf-mcp-unit3.jpg" width="170" alt="Hugging Face MCP, Unit 3" /></a><br/><sub><b>Hugging Face MCP, Unit 3</b><br/>Hugging Face · 2024</sub></td></tr>
<tr><td width="25%" valign="top" align="center"><a href="certificates/udemy-linear-algebra.jpg"><img src="certificates/udemy-linear-algebra.jpg" width="170" alt="Become a Linear Algebra Master" /></a><br/><sub><b>Become a Linear Algebra Master</b><br/>Udemy · 2026</sub></td><td width="25%" valign="top" align="center"><a href="certificates/udemy-deep-learning.jpg"><img src="certificates/udemy-deep-learning.jpg" width="170" alt="A Deep Understanding of Deep Learning (with Python)" /></a><br/><sub><b>A Deep Understanding of Deep Learning (with Python)</b><br/>Udemy · 2026</sub></td><td width="25%" valign="top" align="center"><a href="certificates/google-gdg.jpg"><img src="certificates/google-gdg.jpg" width="170" alt="Google GDG Certificate" /></a><br/><sub><b>Google GDG Certificate</b><br/>Google Developer Groups · 2025</sub></td></tr>
</table>

**Service**

<table>
<tr><td width="25%" valign="top" align="center"><a href="certificates/sac-appreciation.jpg"><img src="certificates/sac-appreciation.jpg" width="170" alt="Certificate of Appreciation, Student Activity Center" /></a><br/><sub><b>Certificate of Appreciation, Student Activity Center</b><br/>KL University · 2022 to 2023</sub></td><td width="25%" valign="top" align="center"><a href="certificates/streetcause.jpg"><img src="certificates/streetcause.jpg" width="170" alt="Certificate of Service, Volunteer" /></a><br/><sub><b>Certificate of Service, Volunteer</b><br/>Street Cause NGO · 2023 to 2024</sub></td></tr>
</table>

## Writing

I write [AI from Scratch](https://blogs.gruheshkurra.com/series/ai/), a blog series that derives models from the maths to the training loop and explains how new LLM systems work inside. Latest posts:

<!-- BLOG-POST-LIST:START --><a href="https://blogs.gruheshkurra.com/blog/jev-system-one-model-explained/">What We Know About How Jev Works, and How the Open Copies Build It</a><br/><a href="https://blogs.gruheshkurra.com/blog/colibri-llm-engine-explained/">Colibri Explained: How a 744B LLM Runs From Disk</a><br/><a href="https://blogs.gruheshkurra.com/blog/convolutional-neural-networks-explained/">Convolutional Neural Networks: CNN Math Explained</a><br/><a href="https://blogs.gruheshkurra.com/blog/deepseek-v4-inside-one-token/">DeepSeek V4 Inside: One Token Through Every Block</a><br/><a href="https://blogs.gruheshkurra.com/blog/looped-transformers-explained/">Looped Transformers Explained: Recurrent Depth and Astra</a><br/><!-- BLOG-POST-LIST:END -->

[All posts](https://blogs.gruheshkurra.com/ai-explanations/) · [RSS](https://blogs.gruheshkurra.com/feed.xml)

---

Email me at [gk326@ic.ac.uk](mailto:gk326@ic.ac.uk) about PhD positions, research roles or collaborations.
