<p align="center">
  <img src="./logo.png" alt="ModelViz" width="360" />
  <br />
  <!-- repo-tagline:start -->
  <strong>🔎 Turn raw ONNX graphs into clean model views 🔎</strong>
  <!-- repo-tagline:end -->
</p>

<p align="center">
  <a href="https://github.com/tsilva/modelviz/actions/workflows/ci.yml?query=branch%3Amain"><img src="https://img.shields.io/github/actions/workflow/status/tsilva/modelviz/ci.yml?branch=main&amp;label=CI" alt="CI workflow status on main" /></a>
  <a href="https://github.com/tsilva/modelviz/actions/workflows/production-delivery.yml?query=branch%3Amain"><img src="https://img.shields.io/github/actions/workflow/status/tsilva/modelviz/production-delivery.yml?branch=main&amp;label=Deploy" alt="Production delivery workflow status on main" /></a>
  <a href="https://github.com/tsilva/modelviz/blob/main/.github/workflows/ci.yml"><img src="https://img.shields.io/badge/Node.js%20tested-24-blue" alt="Tested with Node.js 24" /></a>
  <a href="https://github.com/tsilva/modelviz/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue" alt="MIT license" /></a>
</p>

ModelViz turns an ONNX file into an interactive graph. It parses the file in your browser and groups operators into architecture blocks.

## Try it

[Open ModelViz](https://modelviz.tsilva.eu/) to explore DistilGPT2 in **Architecture** view. Select a block, then choose **Split** to see its ONNX operators alongside it. Choose **Raw** to focus on the operators alone.

Select an operator to trace it back to its block. To inspect your own model, open an ONNX file from disk or use the model browser.

[How ModelViz infers groups](docs/model-inspection.md#architecture-mapping) · [Local setup and checks](docs/model-inspection.md#commands) · [Production delivery](docs/production-delivery.md)

## License

[MIT License](LICENSE).
