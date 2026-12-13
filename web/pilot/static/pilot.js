"use strict";

const source = document.querySelector("#id_source");
if (source) {
  const fields = document.querySelector("#upload-fields");
  function selectSource() {
    fields.hidden = source.value !== "upload";
    for (const input of fields.querySelectorAll("input")) input.disabled = fields.hidden;
  }
  source.addEventListener("change", selectSource);
  selectSource();
}
if (document.querySelector("[data-pending]")) {
  setTimeout(() => location.reload(), 2500);
}

const canvas = document.querySelector("#occupancy");
if (canvas) {
  const series = JSON.parse(document.querySelector("#samples").textContent);
  const slider = document.querySelector("#frame");
  const reading = document.querySelector("#reading");
  const lang = document.documentElement.lang === "en-GB" ? "en-GB" : "pt-BR";
  const format = new Intl.NumberFormat(lang, {maximumFractionDigits: 3});
  slider.max = series.length - 1;
  document.querySelector("#inspect").hidden = false;

  function draw() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    const scale = window.devicePixelRatio || 1;
    canvas.width = Math.round(w * scale);
    canvas.height = Math.round(h * scale);
    const ctx = canvas.getContext("2d");
    ctx.scale(scale, scale);
    const left = 38, right = w - 12, top = 12, bottom = h - 27;
    const first = series[0][1], last = series[series.length - 1][1];
    const max = Math.max(1, ...series.map(row => row[2]));
    const x = time => left + (time - first) / (last - first) * (right - left);
    const y = count => bottom - count / max * (bottom - top);
    ctx.font = "12px system-ui";
    ctx.strokeStyle = "#364857"; ctx.fillStyle = "#b1c2cc";
    ctx.textAlign = "right";
    for (const n of new Set([0, Math.round(max / 2), max])) {
      ctx.beginPath(); ctx.moveTo(left, y(n)); ctx.lineTo(right, y(n)); ctx.stroke();
      ctx.fillText(String(n), left - 7, y(n) + 4);
    }
    ctx.textAlign = "left"; ctx.fillText(format.format(first), left, bottom + 19);
    ctx.textAlign = "right"; ctx.fillText(format.format(last) + " ps", right, bottom + 19);
    ctx.beginPath();
    series.forEach((row, i) => {
      if (i === 0) ctx.moveTo(x(row[1]), y(row[2]));
      else ctx.lineTo(x(row[1]), y(row[2]));
    });
    ctx.lineWidth = 1.8; ctx.strokeStyle = "#6ce3d1"; ctx.stroke();
    if (series.length <= 40) {
      ctx.fillStyle = "#6ce3d1";
      for (const row of series) {
        ctx.beginPath(); ctx.arc(x(row[1]), y(row[2]), 2.6, 0, Math.PI * 2); ctx.fill();
      }
    }
    const [frame, time, count] = series[Number(slider.value)];
    ctx.beginPath(); ctx.strokeStyle = "#e6b386"; ctx.lineWidth = 1;
    ctx.moveTo(x(time), top); ctx.lineTo(x(time), bottom); ctx.stroke();
    ctx.beginPath(); ctx.arc(x(time), y(count), 4, 0, Math.PI * 2);
    ctx.fillStyle = "#e6b386"; ctx.fill();
    reading.value = lang === "en-GB"
      ? "Frame " + frame + " · " + format.format(time) + " ps · " + count + (count === 1 ? " molecule" : " molecules")
      : "Quadro " + frame + " · " + format.format(time) + " ps · " + count + (count === 1 ? " molécula" : " moléculas");
  }
  slider.addEventListener("input", draw);
  new ResizeObserver(draw).observe(canvas);
  draw();
}
