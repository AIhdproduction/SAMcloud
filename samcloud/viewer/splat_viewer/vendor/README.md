# Vendored libraries of the splat viewer

- `three/three.module.js`: three@0.170.0, unchanged, MIT (`three/LICENSE`), the same file as `assets/vendor/three/three.module.js`
- `spark/spark.module.js`: @sparkjsdev/spark@0.1.8, unchanged, MIT (`spark/LICENSE`), draws the Gaussian splats

`index.html` maps the import names `three` and `@sparkjsdev/spark` to these files, so the page works offline.
