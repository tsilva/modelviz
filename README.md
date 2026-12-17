<p align="center">
  <img src="./logo.png" alt="ModelViz" width="360" />
  <br />
  <!-- repo-tagline:start -->
  <strong>🔎 Turn raw ONNX graphs into clean model views 🔎</strong>
  <!-- repo-tagline:end -->
</p>

ModelViz turns an ONNX file into an interactive graph. It parses the file in your browser and groups operators into architecture blocks.

## Try it

[Open ModelViz](https://modelviz.tsilva.eu/) with the included DistilGPT2 example. In **Split** view, select an architecture block. The matching ONNX operators light up, and the inspector shows tensor metadata and the evidence for the grouping.

Select an operator to trace it back to its block. To inspect your own model, open an ONNX file from disk or use the model browser.

[How ModelViz infers groups](docs/model-inspection.md#architecture-mapping) · [Local setup and checks](docs/model-inspection.md#commands) · [Production delivery](docs/production-delivery.md)

## License

[MIT License](LICENSE).
