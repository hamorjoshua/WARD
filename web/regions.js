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

export function maskControls(container, defaults, state, render, status) {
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
    // FileList is live and clears with the picker. Keep the immutable File
    // in history and rebuild the list on undo or a failed replacement.
    function restoreFile() {
      const files = new DataTransfer();
      if (state.maskFiles[name]) files.items.add(state.maskFiles[name].file);
      input.files = files.files;
    }
    const active = state.maskFiles[name];
    if (active) restoreFile();
    controls.hidden = !active;
    function replace(mask) {
      if (mask) {
        state.maskFiles[name] = { ...mask, file: input.files[0] };
        state.regions[name] = { angle, spacing };
      } else {
        delete state.maskFiles[name];
        delete state.regions[name];
      }
      controls.hidden = !mask;
      for (const field of controls.querySelectorAll("input")) {
        field.value = field.defaultValue;
        field.previousElementSibling.querySelector("output").value = field.dataset.initial;
      }
      render();
    }
    input.onchange = async () => {
      const file = input.files[0];
      if (!file) return;
      group.disabled = true;
      try {
        const mask = await grayscale(file);
        if (group.isConnected) replace(mask);
      } catch {
        if (group.isConnected) {
          restoreFile();
          status("Could not read this mask. Try a grayscale PNG.", true);
        }
      } finally { group.disabled = false; }
    };
    group.querySelector("button").onclick = () => {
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
      if (active) {
        slider.value = state.regions[name][key];
        row.querySelector("output").value = slider.value + unit;
      }
      slider.oninput = slider.onchange = event => {
        state.regions[name][key] = Number(slider.value);
        row.querySelector("output").value = slider.value + unit;
        render(event.type === "input");
      };
    }
  }
}
