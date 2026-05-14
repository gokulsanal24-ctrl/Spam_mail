const API_BASE = "";
const typingText = document.getElementById("typingText");
const messageInput = document.getElementById("messageInput");
const predictButton = document.getElementById("predictButton");
const errorText = document.getElementById("errorText");
const resultCard = document.getElementById("resultCard");
const predictionLabel = document.getElementById("predictionLabel");
const confidenceText = document.getElementById("confidenceText");
const spamPercent = document.getElementById("spamPercent");
const spamBar = document.getElementById("spamBar");
const hamProbability = document.getElementById("hamProbability");
const spamProbability = document.getElementById("spamProbability");
const historyList = document.getElementById("historyList");
const clearHistory = document.getElementById("clearHistory");
const themeToggle = document.getElementById("themeToggle");
const accuracyChart = document.getElementById("accuracyChart");
const confusionMatrix = document.getElementById("confusionMatrix");
const dropZone = document.getElementById("dropZone");
const fileInput = document.getElementById("fileInput");
const fileMeta = document.getElementById("fileMeta");
const batchSummary = document.getElementById("batchSummary");
const batchResults = document.getElementById("batchResults");

const HISTORY_KEY = "spam-detector-history";
const title = "Spam Email Detector";
let titleIndex = 0;

function typeTitle() {
  typingText.textContent = title.slice(0, titleIndex);
  titleIndex = titleIndex < title.length ? titleIndex + 1 : title.length;
  setTimeout(typeTitle, titleIndex < title.length ? 72 : 1600);
}

function setLoading(isLoading) {
  predictButton.disabled = isLoading;
  predictButton.classList.toggle("loading", isLoading);
}

function setError(message) {
  errorText.textContent = message || "";
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function getHistory() {
  return JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
}

function saveHistory(items) {
  localStorage.setItem(HISTORY_KEY, JSON.stringify(items.slice(0, 8)));
}

function renderHistory() {
  const history = getHistory();
  historyList.innerHTML = "";

  if (!history.length) {
    historyList.innerHTML = "<p>No predictions yet.</p>";
    return;
  }

  history.forEach((item) => {
    const row = document.createElement("div");
    row.className = "history-item";
    row.innerHTML = `
      <div>
        <strong>${escapeHtml(item.prediction)}</strong>
        <div class="history-message">${escapeHtml(item.message)}</div>
      </div>
      <span class="badge ${item.label}">${item.confidence}%</span>
    `;
    historyList.appendChild(row);
  });
}

function updateResult(data) {
  const isSpam = data.label === "spam";
  resultCard.className = `panel result-card active ${data.label}`;
  predictionLabel.textContent = isSpam ? "Spam detected" : "Not Spam (Ham)";
  confidenceText.textContent = `${data.confidence}% confidence`;
  spamPercent.textContent = `${data.spam_probability}%`;
  spamBar.style.width = `${data.spam_probability}%`;
  hamProbability.textContent = `${data.ham_probability}%`;
  spamProbability.textContent = `${data.spam_probability}%`;
}

async function predictMessage() {
  const message = messageInput.value.trim();
  setError("");

  if (!message) {
    setError("Please enter an email or message first.");
    return;
  }

  setLoading(true);
  try {
    const response = await fetch(`${API_BASE}/api/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message }),
    });

    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || "Prediction failed.");
    }

    updateResult(data);
    saveHistory([{ ...data, message }, ...getHistory()]);
    renderHistory();
  } catch (error) {
    setError(error.message);
  } finally {
    setLoading(false);
  }
}

function renderBatchResults(data) {
  batchSummary.innerHTML = `
    <span class="pill ham">Ham ${data.ham_count}</span>
    <span class="pill spam">Spam ${data.spam_count}</span>
  `;

  if (!data.rows.length) {
    batchResults.innerHTML = "<p>No readable messages were found in the uploaded file.</p>";
    return;
  }

  batchResults.innerHTML = `
    <div class="batch-note">
      Scanned ${data.total} rows using column <strong>${escapeHtml(data.message_column)}</strong>.
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Row</th>
            <th>Message</th>
            <th>Prediction</th>
            <th>Confidence</th>
            <th>Spam %</th>
          </tr>
        </thead>
        <tbody>
          ${data.rows
            .map(
              (row) => `
                <tr>
                  <td>${row.row}</td>
                  <td>${escapeHtml(row.message)}</td>
                  <td><span class="badge ${row.label}">${row.prediction}</span></td>
                  <td>${row.confidence}%</td>
                  <td>${row.spam_probability}%</td>
                </tr>
              `
            )
            .join("")}
        </tbody>
      </table>
    </div>
  `;
}

async function uploadFile(file) {
  setError("");

  if (!file) {
    return;
  }

  const allowed = [".csv", ".xlsx", ".xls"];
  const lowerName = file.name.toLowerCase();
  if (!allowed.some((extension) => lowerName.endsWith(extension))) {
    setError("Please upload a CSV, XLSX, or XLS file.");
    return;
  }

  fileMeta.textContent = `Selected: ${file.name}`;
  setLoading(true);

  try {
    const formData = new FormData();
    formData.append("file", file);

    const response = await fetch(`${API_BASE}/api/predict-batch`, {
      method: "POST",
      body: formData,
    });

    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || "File prediction failed.");
    }

    renderBatchResults(data);
  } catch (error) {
    setError(error.message);
  } finally {
    setLoading(false);
  }
}

function renderMetricBars(metrics) {
  const metricItems = [
    ["Accuracy", metrics.accuracy],
    ["Precision", metrics.precision],
    ["Recall", metrics.recall],
    ["F1", metrics.f1_score],
  ];

  accuracyChart.innerHTML = metricItems
    .map(([label, value]) => {
      const percent = Math.round((Number(value) || 0) * 100);
      return `
        <div class="metric-bar">
          <span>${label}</span>
          <div class="metric-track"><div class="metric-fill" style="width:${percent}%"></div></div>
          <strong>${percent}%</strong>
        </div>
      `;
    })
    .join("");
}

function renderConfusionMatrix(metrics) {
  const matrix = metrics.confusion_matrix || [[0, 0], [0, 0]];
  const cells = [
    ["True Ham", matrix[0]?.[0] || 0],
    ["False Spam", matrix[0]?.[1] || 0],
    ["False Ham", matrix[1]?.[0] || 0],
    ["True Spam", matrix[1]?.[1] || 0],
  ];

  confusionMatrix.innerHTML = cells
    .map(([label, value]) => `<div class="matrix-cell"><span>${label}</span><strong>${value}</strong></div>`)
    .join("");
}

async function loadMetrics() {
  try {
    const response = await fetch(`${API_BASE}/api/metrics`);
    const metrics = await response.json();
    renderMetricBars(metrics);
    renderConfusionMatrix(metrics);
  } catch {
    renderMetricBars({});
    renderConfusionMatrix({});
  }
}

themeToggle.addEventListener("click", () => {
  document.body.classList.toggle("light");
  themeToggle.textContent = document.body.classList.contains("light") ? "Light" : "Dark";
});

predictButton.addEventListener("click", predictMessage);
messageInput.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    predictMessage();
  }
});
clearHistory.addEventListener("click", () => {
  saveHistory([]);
  renderHistory();
});
dropZone.addEventListener("click", () => fileInput.click());
dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropZone.classList.add("dragging");
});
dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("dragging");
});
dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropZone.classList.remove("dragging");
  uploadFile(event.dataTransfer.files[0]);
});
fileInput.addEventListener("change", () => uploadFile(fileInput.files[0]));

typeTitle();
renderHistory();
loadMetrics();
