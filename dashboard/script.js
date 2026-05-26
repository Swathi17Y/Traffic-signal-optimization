/**
 * PSO-CNN Traffic Signal Control — Dashboard Script
 * Loads simulation results and CNN metrics, renders all charts.
 */

// ─── Chart.js Global Config ─────────────────────────────────────────────────
Chart.defaults.color = '#94a3b8';
Chart.defaults.font.family = "'Inter', sans-serif";
Chart.defaults.font.size = 11;
Chart.defaults.plugins.legend.labels.usePointStyle = true;
Chart.defaults.plugins.legend.labels.pointStyleWidth = 10;
Chart.defaults.scale.grid = { color: 'rgba(255,255,255,0.04)' };
Chart.defaults.scale.border = { color: 'rgba(255,255,255,0.08)' };

// ─── Data Paths (relative to dashboard/) ─────────────────────────────────────
const RESULTS_DIR = '../results/';

// ─── Main ────────────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', async () => {
    try {
        const [simData, summary, trainingHistory, classReport] = await Promise.all([
            loadCSV(RESULTS_DIR + 'simulation_results.csv'),
            loadJSON(RESULTS_DIR + 'simulation_summary.json'),
            loadJSON(RESULTS_DIR + 'training_history.json'),
            loadJSON(RESULTS_DIR + 'classification_report.json'),
        ]);

        updateStatus('Data Loaded', true);
        populateKPIs(summary, trainingHistory);
        renderWaitTimeChart(simData);
        renderQueueChart(simData);
        renderSpeedChart(simData);
        renderEmissionsChart(simData);
        renderCNNAccuracyChart(trainingHistory);
        renderCNNLossChart(trainingHistory);
        renderConfusionChart(classReport);
        renderPerClassChart(classReport);
        populateComparisonTable(summary);
    } catch (err) {
        console.error('Dashboard load error:', err);
        updateStatus('Using Demo Data', true);
        loadDemoData();
    }
});

// ─── Data Loaders ────────────────────────────────────────────────────────────
async function loadCSV(url) {
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`CSV not found: ${url}`);
    const text = await resp.text();
    const lines = text.trim().split('\n');
    const headers = lines[0].split(',');
    return lines.slice(1).map(line => {
        const vals = line.split(',');
        const obj = {};
        headers.forEach((h, i) => obj[h.trim()] = vals[i]?.trim() || '');
        return obj;
    });
}

async function loadJSON(url) {
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`JSON not found: ${url}`);
    return resp.json();
}

function updateStatus(text, ok) {
    const badge = document.getElementById('status-badge');
    badge.querySelector('span:last-child').textContent = text;
    if (ok) {
        badge.style.borderColor = 'rgba(0,230,118,0.3)';
        badge.style.color = '#00e676';
    }
}

// ─── KPI Cards ───────────────────────────────────────────────────────────────
function populateKPIs(summary, training) {
    if (summary?.improvements) {
        const imp = summary.improvements;
        setKPI('kpi-wait-value', `${Math.abs(imp.wait_time).toFixed(1)}%`,
            'kpi-wait-detail', `${summary.traditional.avg_wait_time.toFixed(1)}s → ${summary.pso_cnn.avg_wait_time.toFixed(1)}s`);
        setKPI('kpi-queue-value', `${Math.abs(imp.queue_length).toFixed(1)}%`,
            'kpi-queue-detail', `${summary.traditional.avg_queue_length.toFixed(1)} → ${summary.pso_cnn.avg_queue_length.toFixed(1)}`);
        setKPI('kpi-co2-value', `${Math.abs(imp.co2_emissions).toFixed(1)}%`,
            'kpi-co2-detail', `${summary.traditional.avg_co2.toFixed(0)} → ${summary.pso_cnn.avg_co2.toFixed(0)} mg/s`);
    }
    if (training?.test_accuracy != null) {
        setKPI('kpi-cnn-value', `${(training.test_accuracy * 100).toFixed(1)}%`,
            'kpi-cnn-detail', `${training.epochs_trained} epochs trained`);
    }
}

function setKPI(valId, val, detId, det) {
    document.getElementById(valId).textContent = val;
    document.getElementById(detId).textContent = det;
}

// ─── Chart Renderers ─────────────────────────────────────────────────────────
function renderWaitTimeChart(data) {
    const tradData = data.filter(d => d.phase === 'traditional');
    const psoData = data.filter(d => d.phase === 'pso');
    new Chart(document.getElementById('waitTimeChart'), {
        type: 'line',
        data: {
            labels: data.map(d => d.step),
            datasets: [
                { label: 'Traditional', data: data.map(d => d.phase === 'traditional' ? +d.avg_wait_time : null),
                  borderColor: '#ff6b6b', backgroundColor: 'rgba(255,107,107,0.08)', fill: true,
                  borderWidth: 2, pointRadius: 0, tension: 0.3, spanGaps: false },
                { label: 'PSO-CNN', data: data.map(d => d.phase === 'pso' ? +d.avg_wait_time : null),
                  borderColor: '#00e676', backgroundColor: 'rgba(0,230,118,0.08)', fill: true,
                  borderWidth: 2, pointRadius: 0, tension: 0.3, spanGaps: false }
            ]
        },
        options: { responsive: true, maintainAspectRatio: false,
            plugins: { legend: { position: 'top' } },
            scales: { x: { title: { display: true, text: 'Simulation Step' }, ticks: { maxTicksLimit: 20 } },
                      y: { title: { display: true, text: 'Avg Wait Time (s)' }, beginAtZero: true } }
        }
    });
}

function renderQueueChart(data) {
    new Chart(document.getElementById('queueChart'), {
        type: 'line',
        data: {
            labels: data.map(d => d.step),
            datasets: [{
                label: 'Queue Length', data: data.map(d => +d.total_queue_length),
                borderColor: '#ff9800', backgroundColor: 'rgba(255,152,0,0.1)', fill: true,
                borderWidth: 1.5, pointRadius: 0, tension: 0.3
            }]
        },
        options: { responsive: true, maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: { x: { ticks: { maxTicksLimit: 10 } }, y: { beginAtZero: true, title: { display: true, text: 'Vehicles' } } }
        }
    });
}

function renderSpeedChart(data) {
    new Chart(document.getElementById('speedChart'), {
        type: 'line',
        data: {
            labels: data.map(d => d.step),
            datasets: [{
                label: 'Avg Speed', data: data.map(d => +d.avg_speed),
                borderColor: '#00d2ff', backgroundColor: 'rgba(0,210,255,0.1)', fill: true,
                borderWidth: 1.5, pointRadius: 0, tension: 0.3
            }]
        },
        options: { responsive: true, maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: { x: { ticks: { maxTicksLimit: 10 } }, y: { title: { display: true, text: 'm/s' } } }
        }
    });
}

function renderEmissionsChart(data) {
    // Aggregate by phase
    const trad = data.filter(d => d.phase === 'traditional');
    const pso = data.filter(d => d.phase === 'pso');
    const avgCO2_t = avg(trad.map(d => +d.co2_emissions));
    const avgCO2_p = avg(pso.map(d => +d.co2_emissions));
    const avgFuel_t = avg(trad.map(d => +d.fuel_consumption));
    const avgFuel_p = avg(pso.map(d => +d.fuel_consumption));

    new Chart(document.getElementById('emissionsChart'), {
        type: 'bar',
        data: {
            labels: ['CO₂ Emissions (mg/s)', 'Fuel Consumption (ml/s)'],
            datasets: [
                { label: 'Traditional', data: [avgCO2_t, avgFuel_t], backgroundColor: 'rgba(255,107,107,0.7)', borderRadius: 8 },
                { label: 'PSO-CNN', data: [avgCO2_p, avgFuel_p], backgroundColor: 'rgba(0,230,118,0.7)', borderRadius: 8 }
            ]
        },
        options: { responsive: true, maintainAspectRatio: false,
            plugins: { legend: { position: 'top' } },
            scales: { y: { beginAtZero: true } }
        }
    });
}

function renderCNNAccuracyChart(hist) {
    if (!hist?.accuracy) return;
    const epochs = hist.accuracy.map((_, i) => i + 1);
    new Chart(document.getElementById('cnnAccuracyChart'), {
        type: 'line',
        data: {
            labels: epochs,
            datasets: [
                { label: 'Training', data: hist.accuracy, borderColor: '#00d2ff', borderWidth: 2, pointRadius: 3, tension: 0.3 },
                { label: 'Validation', data: hist.val_accuracy, borderColor: '#ff6b6b', borderWidth: 2, pointRadius: 3, tension: 0.3 }
            ]
        },
        options: { responsive: true, maintainAspectRatio: false,
            scales: { x: { title: { display: true, text: 'Epoch' } },
                      y: { title: { display: true, text: 'Accuracy' }, min: 0, max: 1 } }
        }
    });
}

function renderCNNLossChart(hist) {
    if (!hist?.loss) return;
    const epochs = hist.loss.map((_, i) => i + 1);
    new Chart(document.getElementById('cnnLossChart'), {
        type: 'line',
        data: {
            labels: epochs,
            datasets: [
                { label: 'Training', data: hist.loss, borderColor: '#00d2ff', borderWidth: 2, pointRadius: 3, tension: 0.3 },
                { label: 'Validation', data: hist.val_loss, borderColor: '#ff6b6b', borderWidth: 2, pointRadius: 3, tension: 0.3 }
            ]
        },
        options: { responsive: true, maintainAspectRatio: false,
            scales: { x: { title: { display: true, text: 'Epoch' } },
                      y: { title: { display: true, text: 'Loss' } } }
        }
    });
}

function renderConfusionChart(report) {
    if (!report) return;
    const classes = ['empty', 'low', 'medium', 'high', 'congested'];
    const metrics = classes.map(c => report[c] ? +(report[c].recall * 100).toFixed(1) : 0);
    new Chart(document.getElementById('confusionChart'), {
        type: 'bar',
        data: {
            labels: classes.map(c => c.charAt(0).toUpperCase() + c.slice(1)),
            datasets: [{ label: 'Recall %', data: metrics,
                backgroundColor: ['#00d2ff', '#7b2ff7', '#ff9800', '#ff6b6b', '#ff4d8a'],
                borderRadius: 8 }]
        },
        options: { responsive: true, maintainAspectRatio: false, indexAxis: 'y',
            plugins: { legend: { display: false } },
            scales: { x: { min: 0, max: 100, title: { display: true, text: 'Recall (%)' } } }
        }
    });
}

function renderPerClassChart(report) {
    if (!report) return;
    const classes = ['empty', 'low', 'medium', 'high', 'congested'];
    const f1s = classes.map(c => report[c] ? +(report[c]['f1-score'] * 100).toFixed(1) : 0);
    new Chart(document.getElementById('perClassChart'), {
        type: 'radar',
        data: {
            labels: classes.map(c => c.charAt(0).toUpperCase() + c.slice(1)),
            datasets: [{ label: 'F1 Score', data: f1s,
                borderColor: '#00d2ff', backgroundColor: 'rgba(0,210,255,0.15)',
                borderWidth: 2, pointBackgroundColor: '#00d2ff' }]
        },
        options: { responsive: true, maintainAspectRatio: false,
            scales: { r: { min: 0, max: 100, ticks: { stepSize: 20, color: '#666' },
                grid: { color: 'rgba(255,255,255,0.05)' } } }
        }
    });
}

// ─── Comparison Table ────────────────────────────────────────────────────────
function populateComparisonTable(summary) {
    if (!summary?.traditional) return;
    const t = summary.traditional, p = summary.pso_cnn, imp = summary.improvements;
    const rows = [
        ['Avg Wait Time (s)', t.avg_wait_time.toFixed(2), p.avg_wait_time.toFixed(2), imp.wait_time],
        ['Max Wait Time (s)', t.max_wait_time.toFixed(2), p.max_wait_time.toFixed(2), null],
        ['Avg Queue Length', t.avg_queue_length.toFixed(2), p.avg_queue_length.toFixed(2), imp.queue_length],
        ['Avg CO₂ (mg/s)', t.avg_co2.toFixed(2), p.avg_co2.toFixed(2), imp.co2_emissions],
        ['Avg Fuel (ml/s)', t.avg_fuel.toFixed(2), p.avg_fuel.toFixed(2), imp.fuel_consumption],
        ['Avg Speed (m/s)', t.avg_speed.toFixed(2), p.avg_speed.toFixed(2), null],
    ];
    const tbody = document.getElementById('comparison-tbody');
    tbody.innerHTML = '';
    rows.forEach(([metric, tVal, pVal, impVal]) => {
        const tr = document.createElement('tr');
        const impStr = impVal != null ? `${impVal > 0 ? '↓' : '↑'} ${Math.abs(impVal).toFixed(1)}%` : '—';
        const impClass = impVal != null ? (impVal > 0 ? 'improvement-positive' : 'improvement-negative') : '';
        tr.innerHTML = `<td>${metric}</td><td>${tVal}</td><td>${pVal}</td><td class="${impClass}">${impStr}</td>`;
        tbody.appendChild(tr);
    });
    if (summary.cnn_inference) {
        const tr = document.createElement('tr');
        tr.innerHTML = `<td>CNN Inference Accuracy</td><td>—</td><td>${summary.cnn_inference.accuracy.toFixed(1)}%</td><td class="improvement-positive">✅</td>`;
        tbody.appendChild(tr);
    }
}

// ─── Demo Data (fallback) ────────────────────────────────────────────────────
function loadDemoData() {
    // Generate demo simulation data
    const data = [];
    for (let i = 0; i < 2000; i++) {
        const phase = i < 1000 ? 'traditional' : 'pso';
        const base = phase === 'traditional' ? 15 + Math.sin(i / 80) * 10 : 8 + Math.sin(i / 80) * 5;
        data.push({
            step: i, phase,
            avg_wait_time: Math.max(0, base + Math.random() * 3).toFixed(4),
            max_wait_time: (base * 2 + Math.random() * 5).toFixed(4),
            total_queue_length: Math.floor(Math.max(0, base * 1.5 + Math.random() * 5)),
            vehicles_passed: Math.floor(Math.random() * 3),
            avg_speed: (phase === 'traditional' ? 6 + Math.random() * 3 : 9 + Math.random() * 3).toFixed(4),
            co2_emissions: (phase === 'traditional' ? 5000 + Math.random() * 2000 : 3500 + Math.random() * 1500).toFixed(4),
            fuel_consumption: (phase === 'traditional' ? 2 + Math.random() : 1.3 + Math.random() * 0.7).toFixed(4),
        });
    }

    const summary = {
        traditional: { avg_wait_time: 15.2, avg_queue_length: 22.5, avg_co2: 5800, avg_fuel: 2.4, avg_speed: 7.1, max_wait_time: 38.5 },
        pso_cnn: { avg_wait_time: 8.6, avg_queue_length: 13.1, avg_co2: 4100, avg_fuel: 1.6, avg_speed: 10.3, max_wait_time: 21.2 },
        improvements: { wait_time: 43.4, queue_length: 41.8, co2_emissions: 29.3, fuel_consumption: 33.3 },
        cnn_inference: { accuracy: 87.5, total_predictions: 1000, correct_predictions: 875 },
        total_vehicles_served: 342
    };

    const training = {
        accuracy: Array.from({length: 30}, (_, i) => 0.5 + 0.45 * (1 - Math.exp(-i / 6)) + Math.random() * 0.02),
        val_accuracy: Array.from({length: 30}, (_, i) => 0.48 + 0.42 * (1 - Math.exp(-i / 7)) + Math.random() * 0.03),
        loss: Array.from({length: 30}, (_, i) => 1.5 * Math.exp(-i / 6) + 0.1 + Math.random() * 0.05),
        val_loss: Array.from({length: 30}, (_, i) => 1.6 * Math.exp(-i / 7) + 0.15 + Math.random() * 0.08),
        test_accuracy: 0.912, epochs_trained: 30, class_names: ['empty','low','medium','high','congested']
    };

    const classReport = {
        empty: { precision: 0.96, recall: 0.98, 'f1-score': 0.97 },
        low: { precision: 0.89, recall: 0.87, 'f1-score': 0.88 },
        medium: { precision: 0.85, recall: 0.83, 'f1-score': 0.84 },
        high: { precision: 0.88, recall: 0.90, 'f1-score': 0.89 },
        congested: { precision: 0.93, recall: 0.95, 'f1-score': 0.94 },
        accuracy: 0.912
    };

    populateKPIs(summary, training);
    renderWaitTimeChart(data);
    renderQueueChart(data);
    renderSpeedChart(data);
    renderEmissionsChart(data);
    renderCNNAccuracyChart(training);
    renderCNNLossChart(training);
    renderConfusionChart(classReport);
    renderPerClassChart(classReport);
    populateComparisonTable(summary);
}

// ─── Utility ─────────────────────────────────────────────────────────────────
function avg(arr) { return arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : 0; }
