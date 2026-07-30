// Chart.js global defaults for dark theme
Chart.defaults.color = '#94a3b8';
Chart.defaults.font.family = "'Outfit', sans-serif";
Chart.defaults.scale.grid.color = 'rgba(255, 255, 255, 0.05)';

// Color Palette
const colors = {
    blue: '#3b82f6',
    emerald: '#10b981',
    red: '#ef4444',
    purple: '#8b5cf6',
    yellow: '#f59e0b',
    bgBlue: 'rgba(59, 130, 246, 0.2)',
    bgEmerald: 'rgba(16, 185, 129, 0.2)',
    bgRed: 'rgba(239, 68, 68, 0.2)'
};

// --- DOM Elements ---
const elFps = document.getElementById('current-fps');
const elPersonConf = document.getElementById('person-conf');
const elFaceConf = document.getElementById('face-conf');
const elActiveIds = document.getElementById('active-ids');
const elIdSwitches = document.getElementById('id-switches');
const elKalmanEff = document.getElementById('kalman-eff');
const statusBadge = document.getElementById('connection-status');

// --- Chart Instances ---
let fpsChart, latencyChart, gazeChart, earChart, globalMetricsChart;

// --- Initialize Charts ---
function initCharts() {
    // 1. FPS History Chart
    const ctxFps = document.getElementById('fpsChart').getContext('2d');
    fpsChart = new Chart(ctxFps, {
        type: 'line',
        data: {
            labels: Array(20).fill(''),
            datasets: [{
                label: 'FPS',
                data: Array(20).fill(0),
                borderColor: colors.emerald,
                backgroundColor: colors.bgEmerald,
                borderWidth: 2,
                fill: true,
                tension: 0.4,
                pointRadius: 0
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: false,
            plugins: { legend: { display: false } },
            scales: {
                y: { beginAtZero: true, suggestedMax: 60 },
                x: { display: false }
            }
        }
    });

    // 2. Latency Breakdown Chart
    const ctxLatency = document.getElementById('latencyChart').getContext('2d');
    latencyChart = new Chart(ctxLatency, {
        type: 'bar',
        data: {
            labels: ['YOLO11n', 'YuNet', 'Kalman', 'solvePnP', 'Gaze/EAR'],
            datasets: [{
                label: 'Tiempo (ms)',
                data: [0, 0, 0, 0, 0],
                backgroundColor: [colors.blue, colors.emerald, colors.purple, colors.yellow, colors.red],
                borderRadius: 4
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: { duration: 200 },
            plugins: { legend: { display: false } },
            scales: {
                y: { beginAtZero: true, title: { display: true, text: 'Milisegundos' } }
            }
        }
    });

    // 3. Gaze Chart (Scatter for Yaw/Pitch)
    const ctxGaze = document.getElementById('gazeChart').getContext('2d');
    gazeChart = new Chart(ctxGaze, {
        type: 'scatter',
        data: {
            datasets: [{
                label: 'Dirección Mirada',
                data: [{x: 0, y: 0}],
                backgroundColor: colors.blue,
                pointRadius: 6,
                pointBackgroundColor: colors.blue,
                pointBorderColor: '#fff',
                pointBorderWidth: 2
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
                x: { min: -45, max: 45, title: { display: true, text: 'Yaw (Horizontal)' } },
                y: { min: -45, max: 45, title: { display: true, text: 'Pitch (Vertical)' } }
            }
        }
    });

    // 4. EAR (Fatigue) Chart
    const ctxEar = document.getElementById('earChart').getContext('2d');
    earChart = new Chart(ctxEar, {
        type: 'line',
        data: {
            labels: Array(30).fill(''),
            datasets: [
                {
                    label: 'EAR',
                    data: Array(30).fill(0.3),
                    borderColor: colors.blue,
                    borderWidth: 2,
                    tension: 0.3,
                    pointRadius: 0
                },
                {
                    label: 'Umbral Fatiga',
                    data: Array(30).fill(0.2), // Threshold line
                    borderColor: colors.red,
                    borderWidth: 1,
                    borderDash: [5, 5],
                    pointRadius: 0,
                    fill: false
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: false,
            scales: {
                y: { min: 0, max: 0.5 },
                x: { display: false }
            }
        }
    });

    // 5. Global Metrics (Radar)
    const ctxGlobal = document.getElementById('globalMetricsChart').getContext('2d');
    globalMetricsChart = new Chart(ctxGlobal, {
        type: 'radar',
        data: {
            labels: ['Precision', 'Recall', 'F1-Score'],
            datasets: [{
                label: 'Métricas Globales',
                data: [0, 0, 0],
                backgroundColor: colors.bgPurple,
                borderColor: colors.purple,
                pointBackgroundColor: colors.purple,
                borderWidth: 2
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                r: { 
                    min: 0, 
                    max: 1, 
                    ticks: { display: false },
                    grid: { color: 'rgba(255,255,255,0.1)' },
                    angleLines: { color: 'rgba(255,255,255,0.1)' }
                }
            }
        }
    });
}

// --- Update UI with Data ---
function updateDashboard(data) {
    // Text Metrics
    elFps.innerText = data.fps.toFixed(1);
    elPersonConf.innerText = (data.person_conf * 100).toFixed(1) + '%';
    elFaceConf.innerText = (data.face_conf * 100).toFixed(1) + '%';
    elActiveIds.innerText = data.active_ids;
    elIdSwitches.innerText = data.id_switches;
    elKalmanEff.innerText = (data.kalman_efficiency * 100).toFixed(1) + '%';

    // FPS History
    fpsChart.data.datasets[0].data.shift();
    fpsChart.data.datasets[0].data.push(data.fps);
    fpsChart.update();

    // Latency
    latencyChart.data.datasets[0].data = [
        data.latency.yolo,
        data.latency.yunet,
        data.latency.kalman,
        data.latency.solvepnp,
        data.latency.gaze_ear
    ];
    latencyChart.update();

    // Gaze
    gazeChart.data.datasets[0].data = [{x: data.gaze.yaw, y: data.gaze.pitch}];
    gazeChart.update();

    // EAR
    earChart.data.datasets[0].data.shift();
    earChart.data.datasets[0].data.push(data.ear);
    earChart.update();

    // Global Metrics (Update less frequently in reality, but mock here)
    globalMetricsChart.data.datasets[0].data = [data.global.precision, data.global.recall, data.global.f1];
    globalMetricsChart.update();
}

// --- WebSocket & Mock Logic ---
let isMocking = false;
let mockInterval = null;

function setConnectionStatus(status) {
    if (status === 'connected') {
        statusBadge.className = 'status-badge connected';
        statusBadge.innerHTML = '<span class="dot"></span> Conectado a Attention Edge';
        if (isMocking) { clearInterval(mockInterval); isMocking = false; }
    } else {
        statusBadge.className = 'status-badge disconnected';
        statusBadge.innerHTML = '<span class="dot"></span> Esperando Conexión (Modo Demo)';
        startMockData();
    }
}

function startMockData() {
    if (isMocking) return;
    isMocking = true;
    
    let id_sw = 0;
    mockInterval = setInterval(() => {
        // Generate random realistic data
        if (Math.random() > 0.95) id_sw += 1;
        
        const mockData = {
            fps: 28 + (Math.random() * 4 - 2), // ~30 fps
            person_conf: 0.85 + Math.random() * 0.1,
            face_conf: 0.90 + Math.random() * 0.08,
            active_ids: Math.floor(Math.random() * 3) + 1,
            id_switches: id_sw,
            kalman_efficiency: 0.92 + Math.random() * 0.05,
            latency: {
                yolo: 15 + Math.random() * 5,
                yunet: 8 + Math.random() * 2,
                kalman: 1 + Math.random() * 0.5,
                solvepnp: 2 + Math.random() * 1,
                gaze_ear: 3 + Math.random() * 1
            },
            gaze: {
                yaw: (Math.random() * 30 - 15),
                pitch: (Math.random() * 20 - 10)
            },
            ear: 0.28 + (Math.random() * 0.1 - 0.05), // Drops below 0.2 sometimes
            global: {
                precision: 0.91,
                recall: 0.88,
                f1: 0.89
            }
        };

        // Simulate blink
        if (Math.random() > 0.9) mockData.ear = 0.15; 

        updateDashboard(mockData);
    }, 100); // 10 updates per second for smooth charts
}

function connectWebSocket() {
    // Leer IP y Puerto desde el objeto de configuración generado por Python (o usar defaults)
    const host = (window.APP_CONFIG && window.APP_CONFIG.host) ? window.APP_CONFIG.host : '127.0.0.1';
    const port = (window.APP_CONFIG && window.APP_CONFIG.port) ? window.APP_CONFIG.port : 8765;
    
    // Conectar al servidor de Python dinámicamente
    const ws = new WebSocket(`ws://${host}:${port}/ws`);

    ws.onopen = () => {
        console.log('Conectado al servidor de Attention Edge');
        setConnectionStatus('connected');
    };

    ws.onmessage = (event) => {
        try {
            const data = JSON.parse(event.data);
            updateDashboard(data);
        } catch (e) {
            console.error('Error parseando datos:', e);
        }
    };

    ws.onclose = () => {
        console.log('Desconectado. Reconectando en 3s...');
        setConnectionStatus('disconnected');
        setTimeout(connectWebSocket, 3000);
    };

    ws.onerror = (err) => {
        // Silenciosamente fallar hacia el modo demo
        ws.close();
    };
}

// --- Init ---
document.addEventListener('DOMContentLoaded', () => {
    initCharts();
    connectWebSocket(); // Start WS, will fallback to mock if python server is not running
});
