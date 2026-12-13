---
site:
  hide_authors: true
  hide_outline: true
---

# Books, Labs & Courses

Explore books, courses and hands-on labs with worked examples, exercises and experiments.

Offline support varies by lab. If a lab offers an offline copy in **App status**, save it and wait for confirmation before disconnecting. Externally hosted Linux runners and external documentation still need internet access.

```{contents} Browse by topic
:context: page
:depth: 1
:class: labs-topics
```

## Computer Systems

```{div}
:class: resource-list labs-entries

- [Digital Design](https://snowch.github.io/digital-design/)

  Build from bits and logic gates towards a working computer

- [Bit Lab](https://snowch.github.io/bit-lab/)

  Explore binary and hexadecimal, fixed-width arithmetic, CPU flags, masks, shifts and byte order through interactive experiments and checked questions. **Draft course.**

- [Arm Assembly Lab](https://snowch.github.io/assembly-lab/)

  Step through 64-bit Arm instructions with the corresponding C alongside them

- [RISC-V Assembly Lab](https://snowch.github.io/riscv-assembly-lab/)

  Learn RISC-V through focused lessons: edit, compile, debug and run real assembly and C in an xv6 guest, all in your browser

- [Pico Embedded Systems Lab](https://snowch.github.io/pico-embedded-lab/)

  Compile and execute real RISC-V assembly in your browser, inspect CPU instructions and explore GPIO on a virtual Pico 2. **Early preview.**

- [ROS 2 Playground](https://snowch.github.io/ros2-playground/)

  Learn ROS 2 Jazzy with editable C++ programs, from message delivery and sensors to path planning and robot arms. Wait for **Ready offline** to study without a connection. **17 modules · 54 lessons.**

- [FreeRTOS Lab](https://snowch.github.io/FreeRTOS-lab/)

  Learn real-time tasks, scheduling and deadlines through editable C programs compiled and executed in your browser against the actual FreeRTOS kernel on an emulated RISC-V CPU. An optional Pico 2 hardware track is planned. **Active development — Chapter 1 available.**

- [xv6 Lab](https://snowch.github.io/xv6-lab/)

  Learn how an operating system works through 99 source-led lessons and 25 kernel-explorer experiments with a real xv6 kernel, covering processes, virtual memory, scheduling and filesystems

- [Systems Performance Lab](https://snowch.github.io/systems-performance-lab/) — *In development*

  Investigate where Linux workloads spend time using browser experiments and measurements from real hardware. [View the course outline](https://github.com/snowch/systems-performance-lab/issues/1).

- [C Network Programming Lab](https://snowch.github.io/c-network-programming-lab/)

  Start with Linux socket APIs in C, then work through TCP, UDP, DNS, TLS, Unix-domain sockets and loopback diagnostics

- [C Linux Systems Lab](https://snowch.github.io/c-linux-systems-lab/)

  Start with Linux API return values, errno and file I/O, then explore processes, concurrency, event loops, tracing and supervision

- [Linux Troubleshooting with strace Lab](https://snowch.github.io/linux-troubleshooting-lab/)

  Use strace to diagnose file, permission, process, pipe and loopback network failures in an offline Linux guest

- [Introduction to Linux Device Drivers in C](https://snowch.github.io/c-linux-device-driver-lab/)

  Start with module load, unload and parameters before testing character devices, wait queues, memory mapping and synthetic platform binding

- [CUDA C++ Lab](https://snowch.github.io/cuda-cpp-lab/)

  Investigate tensor layouts, memory access and GPU execution through browser simulations and downloadable CUDA/PyTorch examples

- [CUDA Python Lab](https://snowch.github.io/cuda-python-lab/)

  Write and trace CUDA kernels in Python through browser experiments, then export notebooks to verify and profile them on an NVIDIA GPU

- [GPU Infrastructure Lab](https://snowch.github.io/gpu-infrastructure-lab/) — *Planned*

  Plan, diagnose and operate GPU systems using captured hardware evidence, browser-based analysis and native terminal exercises. [View the curriculum plan](https://github.com/snowch/gpu-infrastructure-lab/issues/1).
```

## Programming

```{div}
:class: resource-list labs-entries

- [Python Foundry](https://snowch.github.io/python-foundry/)

  Learn Python from your first program to tested, multi-file applications through editable browser examples, independent practice, data structures and algorithms, and a TinyDB database project. **20 focused labs · 122 lessons**

- [C Foundry](https://snowch.github.io/c-foundry/)

  Learn C, memory management, algorithms and database internals through editable examples and experiments in Browser Linux. **11 parts**

- [C++ Foundry](https://snowch.github.io/cpp-foundry/)

  Explore modern C++20, ownership, resource management, algorithms and database components with runnable examples. **10 focused labs · 270 lessons**

- [Rust Foundry](https://snowch.github.io/rust-foundry/)

  Learn Rust, ownership and borrowing through browser-compiled examples and exercises, then build a database through optional TinyDB projects. **14 focused labs · 85 lessons**

- <span id="go-foundry"></span>[Go Foundry](https://snowch.github.io/go-foundry/)

  Learn Go from first programs to concurrency, data structures, algorithms and a persistent database. **12 focused labs · 113 runnable lessons**

```

## Data Engineering

Parquet Lab builds the reader used by Query Engine Lab, so they work well in that order.

```{div}
:class: resource-list labs-entries

- [Parquet Lab](https://snowch.github.io/parquet-book/) — *Parquet, byte by byte*

  Build a Parquet reader in Python and Rust using real file bytes, interactive examples and browser exercises

- [Query Engine Lab](https://snowch.github.io/query-engine-book/) — *Queries, operator by operator*

  Build a Python query engine on Apache Arrow and compare operator costs with DuckDB. **In progress.**

- [Iceberg Lab](https://snowch.github.io/iceberg-lab/)

  Explore table metadata, snapshots, schema evolution, pruning, maintenance and governance through 42 focused browser lessons with real Iceberg experiments running in WebAssembly

- [PostgreSQL Lab](https://snowch.github.io/postgresql-lab/)

  Investigate query plans, indexes, transactions, migrations and recovery with editable SQL running in the browser and optional PostgreSQL server extensions

- [Transactions Lab](https://snowch.github.io/transactions-lab/)

  Design, break and repair transactions across databases, file systems and distributed workflows through editable SQL, controlled failure experiments and real-system extensions

- [Event Streaming Lab](https://snowch.github.io/event-streaming-lab/)

  Explore events, state, windows, replay and recovery through real Bytewax and Kafka protocol experiments running inside browser Linux

- [Messaging Patterns Lab](https://snowch.github.io/messaging-patterns-lab/)

  Explore messaging patterns, routing, queues, retries and acknowledgements through 20 real ZeroMQ investigations and 10 deeper readings in your browser

- [Sizing & TCO Lab](sizing.md)

  Adjust capacity and cost models, explore uncertainty and sensitivity, and trace inputs to their sources

- [Benchmarking Lab](https://snowch.github.io/benchmarking-lab/chapters/start-here.html)

  Design fair technology comparisons, run browser experiments and downloadable service harnesses, analyse evidence and build a recommendation

- [Metadata Systems](https://snowch.github.io/metadata-book/)

  Understand metadata collection, lineage, quality, governance and controlled reuse through worked examples and a visual metadata map
```

## Machine Learning & AI

```{div}
:class: resource-list labs-entries

- [ML-101](https://github.com/snowch/ml-101/blob/main/00-README-FIRST.ipynb)

  Practise machine learning fundamentals with scikit-learn

- [PyTorch Lab](https://snowch.github.io/pytorch-lab/)

  Edit and run real PyTorch on the CPU in your browser, from tensors and autograd to training image classifiers and a tiny causal decoder

- [Embeddings at Scale](embeddings.md)

  Vector representations, similarity search and deploying embedding systems at scale

- [Observability & Anomaly Detection](anomaly-detection.md)

  Work through notebooks and examples for embeddings, anomaly detection and deployment with observability data

- [Reinforcement Learning Lab](https://snowch.github.io/reinforcement-learning-lab/)

  Explore decisions, feedback and learning through original interactive experiments that execute locally in WebAssembly. **Early release — Chapter 0 available.**
```

## Embedded Systems & Robotics Specialism

Follow a bit from a register to a microcontroller pin, then explore how software controls a robot’s motion. Start with C Foundry if you’re new to C, or jump to the Pico lab if you’re ready to program a virtual microcontroller.

```{div}
:class: resource-list labs-entries

- [Bit Lab](https://snowch.github.io/bit-lab/)

  Use a bit mask to inspect or change one flag while preserving the others. **Draft course.**

- [Digital Design](https://snowch.github.io/digital-design/)

  See how logic gates combine to store bits and build a working computer.

- [C Foundry](https://snowch.github.io/c-foundry/)

  Learn C pointers and arrays, then read compiler listings to see how the processor uses registers and memory.

- [Arm Assembly Lab](https://snowch.github.io/assembly-lab/)

  Step through Arm instructions alongside the C code that produced them.

- [RISC-V Assembly Lab](https://snowch.github.io/riscv-assembly-lab/)

  Edit and debug C and RISC-V assembly in xv6 before trying RISC-V on a virtual Pico 2.

- [Pico Embedded Systems Lab](https://snowch.github.io/pico-embedded-lab/)

  Run RISC-V assembly on a virtual Pico 2 and explore its general-purpose input and output pins. **Early preview.**

- [FreeRTOS Lab](https://snowch.github.io/FreeRTOS-lab/)

  Edit C programs to see how the FreeRTOS kernel schedules tasks on an emulated RISC-V processor. **Chapter 1 available.**

- [C++ Foundry](https://snowch.github.io/cpp-foundry/)

  Practise managing object lifetimes and resources in modern C++ before writing robot controllers.

- [ROS 2 Playground](https://snowch.github.io/ros2-playground/)

  Program a simulated warehouse robot, test how it responds to a failed laser and transfer the final controller to an optional native ROS 2 Jazzy package. **17 modules · 54 lessons.**

```

## GPU Specialism

A cross-topic learning path through GPU programming, ML applications and infrastructure. These courses also appear in their original topic groups. Choose the level that matches your goal; the list is not a required sequence.

```{div}
:class: resource-list labs-entries

- [CUDA C++ Lab](https://snowch.github.io/cuda-cpp-lab/)

  Understand GPU architecture and kernel execution through CUDA C++.

- [CUDA Python Lab](https://snowch.github.io/cuda-python-lab/)

  Write and optimise kernels, investigate memory, peer transfers and collective algorithms.

- [PyTorch Lab](https://snowch.github.io/pytorch-lab/)

  Build and optimise ML applications. [Distributed ML lessons are planned](https://github.com/snowch/pytorch-lab/issues/10).

- [GPU Infrastructure Lab](https://snowch.github.io/gpu-infrastructure-lab/) — *Planned*

  Plan capacity and placement, analyse telemetry and topology, and practise native GPU cluster operations. [View the planned curriculum and requirements](https://github.com/snowch/gpu-infrastructure-lab/issues/1).

- [Systems Performance Lab](https://snowch.github.io/systems-performance-lab/) — *In development*

  Supporting study: diagnose host-side Linux performance and resource bottlenecks.

- [Benchmarking Lab](https://snowch.github.io/benchmarking-lab/chapters/start-here.html)

  Supporting study: design fair comparisons and interpret measured performance evidence.

```

## Mathematics

```{div}
:class: resource-list labs-entries

- [Linear Algebra V2](https://snowch.github.io/learn_linear_algebra/interactive/)

  Explore vectors, transformations, linear systems, decompositions and PCA through visual experiments, guided practice and optional Python running in the browser

- [Monte Carlo Lab](https://snowch.github.io/monte-carlo-lab/)

  Model uncertainty, compare scenarios and make decisions through 60 core and 16 advanced Python investigations running in your browser

- [Probability Distributions Lab](https://snowch.github.io/probability-distributions-lab/)

  Learn to read, choose and test probability distributions through 48 interactive browser lessons, with optional Python investigations

- [SymPy Lab](https://snowch.github.io/sympy-lab/)

  Learn symbolic algebra, equations, calculus and matrices through 48 Python investigations running in your browser, with optional maths refresher panels

- [Probability](probability/probability.md)

  Probability rules, conditional probability, distributions and Python examples

- [Linear Algebra](linear-algebra.md)

  Vectors, matrices, eigenvalues and singular value decomposition, with SageMath exercises

- [Matrix Calculus](matrix-calculus.md)

  Matrix derivatives, gradients, Jacobians and Hessians for machine learning
```

## Research & Evidence

```{div}
:class: resource-list labs-entries

- [Quant Research Lab](https://snowch.github.io/quant-research-lab/)

  Work through quantitative finance and systematic trading research using worked maths, reproducible Python labs, and a volatility-hedging capstone. **4 parts · 60 core lessons**

- [Scientific Method Lab](https://snowch.github.io/scientific-method-lab/)

  Design fair experiments, analyse uncertainty and test hypotheses through 30 short Python investigations running in your browser

- [Causal Inference Lab](https://snowch.github.io/causal-inference-lab/)

  Infer causal effects from observational data through 18 browser Python investigations covering causal diagrams, fair comparisons and the assumptions behind each estimate

- [Sensitivity Analysis Lab](https://snowch.github.io/sensitivity-analysis-lab/)

  Use simulations and logs to find what drives an outcome, then apply the methods to a household electricity budget
```

## Media

```{div}
:class: resource-list labs-entries

- [Video Lab](https://snowch.github.io/video-lab/)

  Run editable FFmpeg and ffprobe commands in the browser to practise cutting, joining, framing, sound, subtitles and export
```

Arm Assembly Lab, CUDA C++ Lab and Video Lab also support offline learning. Follow each lab's instructions to prepare its offline content.

## Wellbeing & self-reflection

[Wellbeing Lab](https://snowch.github.io/wellbeing-lab/) brings together eight practical labs. Choose a direction, explore the evidence and try a personally useful change. Records stay in the current tab unless you choose device saving within a lab.

````{div}
:class: resource-list labs-entries

```{include} includes/wellbeing-labs.md
```
````

## Psychology

The [Common Ground series](common-ground.md) offers introductory psychology courses, a short neuroscience companion and an applied behavioural science capstone, with recorded narration, interactive practice and offline access.

````{div}
:class: resource-list labs-entries

```{include} includes/common-ground-courses.md
```
````

```{div}
:class: resource-list labs-entries

- [Human Biochemistry Lab](https://snowch.github.io/human-biochemistry-lab/)

  Explore chemical signalling, sleep, stress, appetite and behaviour through 60 lessons across 15 chapters. Work through evidence comparisons and a fictional investigation capstone. **Educational draft. Scientific editorial review by independent Codex agents.**

- [Everyday CBT](https://snowch.github.io/everyday-cbt/)

  Learn introductory CBT skills through twelve illustrated stories, recorded narration, decisions and practical labs. **Draft course; practitioner review pending.**

- [Understanding People](https://snowch.github.io/understanding-people/)

  Understand what drives people through psychology, sociology and decision science, with practical habits and an expanded reference library
```
