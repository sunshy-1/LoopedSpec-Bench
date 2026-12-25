# Third-Party Components

| Component | Source | Local changes |
| --- | --- | --- |
| Recurrent serving | [LoopSpec](https://github.com/kaist-flexml-lab/loopspec/tree/41aa710ed7c9ce908cffa03597be5d1df19d7b56) and [CopyLoop](https://github.com/dualverse-ai/copyloop/tree/75f802ee) | Local runtime profiles, target adapters, request scheduling and measurement hooks |
| Serving runtime | [SGLang](https://github.com/sgl-project/sglang) | Model and scheduler overlays |
| Lookahead | [LoopAhead](https://github.com/zixuan264/LoopAhead/tree/562719e77e944e9e3df2365a98dcd54c3b8cf51c) | Cooperative scheduling, batched execution and head loading |
| Tree verification | [DDTree](https://github.com/liranringel/ddtree) | Local kernel builds and batching |
| Draft training | [SpecForge](https://github.com/sgl-project/SpecForge) | Local training adapters. The framework is installed separately. |

Retained notices and license texts cover their respective components.

- [CopyLoop notice](licenses/CopyLoop.NOTICE.md) and [license](licenses/CopyLoop.LICENSE)
- [SGLang license](licenses/SGLang.LICENSE)
- [LoopAhead license](evaluation/loopahead/LICENSE)
- [DDTree license](evaluation/runtime/DDTree.LICENSE)

The CopyLoop license covers the original contributions of its authors. It does not establish redistribution rights for the upstream LoopSpec code. Models and datasets remain subject to their respective terms.
