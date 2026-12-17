// Masks live only as long as the source. Send their pixels once to the worker.
async function grayscale(file) {
  const bitmap = await createImageBitmap(file);
  const scale = Math.min(1, 2400 / Math.max(bitmap.width, bitmap.height));
  const width = Math.max(1, Math.round(bitmap.width * scale));
  const height = Math.max(1, Math.round(bitmap.height * scale));
  const canvas = Object.assign(document.createElement("canvas"), { width, height });
  const ctx = canvas.getContext("2d", { alpha: false });
  ctx.drawImage(bitmap, 0, 0, width, height);
  bitmap.close();
  const rgba = ctx.getImageData(0, 0, width, height).data;
  const pixels = new Uint8Array(width * height);
  for (let i = 0; i < pixels.length; i++) {
    const j = 4 * i;
    pixels[i] = Math.round(0.299 * rgba[j] + 0.587 * rgba[j + 1] + 0.114 * rgba[j + 2]);
  }
  return { width, height, bytes: pixels.buffer };
}

export function maskControls(container, defaults, state, worker, render, status) {
  state.regions = {};
  container.replaceChildren();
  for (const [name, [angle, spacing]] of Object.entries(defaults)) {
    const group = document.createElement("fieldset");
    const label = name[0].toUpperCase() + name.slice(1);
    group.innerHTML = `<legend>${label}</legend>
      <input id="mask-${name}" aria-label="${label} mask" type="file" accept="image/*">
      <div hidden><button type="button" class="btn">Clear ${name} mask</button></div>`;
    container.append(group);
    const input = group.querySelector("input");
    const controls = group.querySelector("div");
    group.disabled = !state.loaded;
    let appliedFiles;
    function replace(mask) {
      worker.postMessage({ type: "mask", id: state.loadId, name, ...mask }, mask ? [mask.bytes] : []);
      if (mask) state.regions[name] = { angle, spacing };
      else delete state.regions[name];
      controls.hidden = !mask;
      for (const field of controls.querySelectorAll("input")) {
        field.value = field.defaultValue;
        field.previousElementSibling.querySelector("output").value = field.dataset.initial;
      }
      render();
    }
    input.onchange = async () => {
      const files = input.files;
      const file = files[0];
      if (!file) return;
      group.disabled = true;
      try {
        const mask = await grayscale(file);
        if (group.isConnected) {
          replace(mask);
          appliedFiles = files;
        }
      } catch {
        if (group.isConnected) {
          if (appliedFiles) input.files = appliedFiles;
          else input.value = "";
          status("Could not read this mask. Try a grayscale PNG.", true);
        }
      } finally { group.disabled = false; }
    };
    group.querySelector("button").onclick = () => {
      appliedFiles = null;
      input.value = "";
      replace(null);
    };
    for (const [key, title, min, max, step, value, unit] of [
      ["angle", "Rotation", -90, 90, 1, angle, "°"],
      ["spacing", "Spacing", 0.5, 2, 0.05, spacing, "×"],
    ]) {
      const id = `${name}-${key}`;
      const row = document.createElement("div");
      row.className = "control";
      row.innerHTML = `<div class="control-head"><label for="${id}">${label} ${title.toLowerCase()}</label>
        <output for="${id}">${value}${unit}</output></div>
        <input id="${id}" type="range" min="${min}" max="${max}" step="${step}"
               value="${value}" data-initial="${value}${unit}">`;
      controls.append(row);
      const slider = row.querySelector("input");
      slider.oninput = slider.onchange = event => {
        state.regions[name][key] = Number(slider.value);
        row.querySelector("output").value = slider.value + unit;
        render(event.type === "input");
      };
    }
  }
}
