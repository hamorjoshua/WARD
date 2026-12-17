// Periodic ink lines can beat against the display's pixel grid. For small
// proofs, low-pass in both directions before the final reduction. Precompute
// a three-lobe Lanczos kernel for each destination column or row.
function kernels(input, output) {
  const step = input / output;
  const sinc = (x) => x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x);
  return Array.from({ length: output }, (_, i) => {
    const center = (i + 0.5) * step - 0.5;
    const first = Math.max(0, Math.ceil(center - 3 * step));
    const last = Math.min(input - 1, Math.floor(center + 3 * step));
    const weights = new Float32Array(last - first + 1);
    let sum = 0;
    for (let j = 0; j < weights.length; j++) {
      const x = (first + j - center) / step;
      weights[j] = sinc(x) * sinc(x / 3);
      sum += weights[j];
    }
    for (let j = 0; j < weights.length; j++) weights[j] /= sum;
    return { first, weights };
  });
}

function reduceGray(src, ctx, w, h) {
  const pixels = src.getContext("2d").getImageData(0, 0, src.width, src.height).data;
  const cols = kernels(src.width, w);
  const rows = kernels(src.height, h);
  const tmp = new Float32Array(w * src.height);
  // All three channels are identical and the print is opaque.
  for (let y = 0; y < src.height; y++) {
    for (let x = 0; x < w; x++) {
      const { first, weights } = cols[x];
      let sum = 0;
      for (let j = 0; j < weights.length; j++) {
        sum += weights[j] * pixels[4 * (y * src.width + first + j)];
      }
      tmp[y * w + x] = sum;
    }
  }
  const frame = ctx.createImageData(w, h);
  for (let y = 0; y < h; y++) {
    const { first, weights } = rows[y];
    for (let x = 0; x < w; x++) {
      let sum = 0;
      for (let j = 0; j < weights.length; j++) sum += weights[j] * tmp[(first + j) * w + x];
      const i = 4 * (y * w + x);
      frame.data[i] = frame.data[i + 1] = frame.data[i + 2] = sum;
      frame.data[i + 3] = 255;
    }
  }
  ctx.putImageData(frame, 0, 0);
}

export function drawPreview(image, canvas, w, h, pitch) {
  // Bound CPU work on high-density displays. Larger proofs can show each
  // line individually, so let the browser handle the last step there.
  const filter = pitch < 3.2 && w * h < 800000 && Math.min(w, h) > 1;
  const limit = filter ? 3 : 2;
  let src = image;
  while (src.width >= limit * w && src.height >= limit * h) {
    const half = document.createElement("canvas");
    Object.assign(half, { width: Math.ceil(src.width / 2), height: Math.ceil(src.height / 2) });
    const ctx = half.getContext("2d");
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(src, 0, 0, half.width, half.height);
    src = half;
  }
  Object.assign(canvas, { width: w, height: h });
  const ctx = canvas.getContext("2d");
  if (filter) {
    if (src === image) {
      src = document.createElement("canvas");
      Object.assign(src, { width: image.naturalWidth, height: image.naturalHeight });
      src.getContext("2d").drawImage(image, 0, 0);
    }
    reduceGray(src, ctx, w, h);
  } else {
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(src, 0, 0, w, h);
  }
}
