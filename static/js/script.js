(() => {
  const fileInput = document.getElementById('fileInput');
  const chooseBtn = document.getElementById('chooseBtn');
  const uploadForm = document.getElementById('uploadForm');
  const uploadBtn = document.getElementById('uploadBtn');
  const resetBtn = document.getElementById('resetBtn');

  const dropInner = document.querySelector('.dropzone-inner');

  const previewImg = document.getElementById('previewImg');
  const previewPlaceholder = document.getElementById('previewPlaceholder');

  const errorBox = document.getElementById('errorBox');

  const resultsSection = document.getElementById('resultsSection');
  const spinnerRow = document.getElementById('spinnerRow');

  const aiValue = document.getElementById('aiValue');
  const realValue = document.getElementById('realValue');
  const meterFill = document.getElementById('meterFill');
  const meterCaption = document.getElementById('meterCaption');

  const progressBarFill = document.querySelector('.progress-bar-fill');
  const progressText = document.getElementById('progressText');

  const heatmapCanvas = document.getElementById('heatmapCanvas');
  const heatmapCtx = heatmapCanvas ? heatmapCanvas.getContext('2d') : null;

  let selectedFile = null;

  const ALLOWED = new Set(['png', 'jpg', 'jpeg', 'webp']);

  function setError(msg) {
    if (!msg) {
      errorBox.hidden = true;
      errorBox.textContent = '';
      return;
    }
    errorBox.textContent = msg;
    errorBox.hidden = false;
  }

  function setLoading(isLoading) {
    spinnerRow.hidden = !isLoading;
    uploadBtn.disabled = isLoading;
    chooseBtn.disabled = isLoading;
    resetBtn.disabled = isLoading;
  }

  function setProgress(pct, text) {
    const clamped = Math.max(0, Math.min(100, pct));
    progressBarFill.style.width = clamped + '%';
    progressBarFill.parentElement.setAttribute('aria-valuenow', String(clamped));
    if (text) progressText.textContent = text;
  }

  function drawFakeHeatmap(seed = 0) {
    // Bonus: simple animated-ish overlay using random noise.
    // This is a debug placeholder until backend returns a true heatmap.
    if (!heatmapCtx) return;

    const w = heatmapCanvas.width;
    const h = heatmapCanvas.height;

    heatmapCtx.clearRect(0, 0, w, h);

    // Background
    const grd = heatmapCtx.createLinearGradient(0, 0, w, h);
    grd.addColorStop(0, 'rgba(109,91,255,0.08)');
    grd.addColorStop(1, 'rgba(39,212,255,0.06)');
    heatmapCtx.fillStyle = grd;
    heatmapCtx.fillRect(0, 0, w, h);

    // Noise blobs
    for (let i = 0; i < 180; i++) {
      const x = (Math.random() * w + seed * 17) % w;
      const y = (Math.random() * h + seed * 31) % h;
      const r = 10 + Math.random() * 55;
      const alpha = 0.03 + Math.random() * 0.09;

      const c = Math.random() > 0.5 ? 'rgba(109,91,255,' : 'rgba(39,212,255,';
      heatmapCtx.beginPath();
      heatmapCtx.fillStyle = c + alpha + ')';
      heatmapCtx.arc(x, y, r, 0, Math.PI * 2);
      heatmapCtx.fill();
    }

    // Scanlines
    heatmapCtx.strokeStyle = 'rgba(255,255,255,0.05)';
    heatmapCtx.lineWidth = 1;
    for (let y = 0; y < h; y += 6) {
      heatmapCtx.beginPath();
      heatmapCtx.moveTo(0, y);
      heatmapCtx.lineTo(w, y);
      heatmapCtx.stroke();
    }

    // Frame
    heatmapCtx.strokeStyle = 'rgba(255,255,255,0.14)';
    heatmapCtx.strokeRect(0.5, 0.5, w - 1, h - 1);
  }

  function updatePreview(file) {
    if (!file) return;
    previewPlaceholder.hidden = true;
    previewImg.hidden = false;

    const reader = new FileReader();
    reader.onload = () => {
      previewImg.src = reader.result;
    };
    reader.readAsDataURL(file);
  }

  function validateFile(file) {
    if (!file) return 'No file selected.';
    const parts = file.name.split('.');
    const ext = parts[parts.length - 1].toLowerCase();
    if (!ALLOWED.has(ext)) return 'Invalid file type. Allowed: png, jpg, jpeg, webp';
    const maxMB = 10;
    if (file.size > maxMB * 1024 * 1024) return `File too large. Max ${maxMB}MB.`;
    return null;
  }

  function enableControls(isEnabled) {
    uploadBtn.disabled = !isEnabled;
    resetBtn.disabled = !isEnabled;
  }

  function setSelectedFile(file) {
    selectedFile = file;

    const err = validateFile(file);
    setError(err);

    if (err) {
      previewImg.hidden = true;
      previewPlaceholder.hidden = false;
      resultsSection.hidden = true;
      enableControls(false);
      return;
    }

    updatePreview(file);
    enableControls(true);
    resultsSection.hidden = true;
  }

  // Choose / input
  chooseBtn.addEventListener('click', () => fileInput.click());
  fileInput.addEventListener('change', (e) => {
    const file = e.target.files && e.target.files[0] ? e.target.files[0] : null;
    setSelectedFile(file);
  });

  // Drag/drop
  ['dragenter', 'dragover'].forEach(evt => {
    dropInner.parentElement.addEventListener(evt, (e) => {
      e.preventDefault();
      dropInner.classList.add('dragover');
    });
  });

  ['dragleave', 'drop'].forEach(evt => {
    dropInner.parentElement.addEventListener(evt, (e) => {
      e.preventDefault();
      dropInner.classList.remove('dragover');
    });
  });

  dropInner.parentElement.addEventListener('drop', (e) => {
    const file = e.dataTransfer && e.dataTransfer.files ? e.dataTransfer.files[0] : null;
    setSelectedFile(file);
  });

  // Upload
  uploadForm.addEventListener('submit', (e) => {
    e.preventDefault();
    if (!selectedFile) {
      setError('Select an image first.');
      return;
    }

    setLoading(true);
    setError(null);
    resultsSection.hidden = true;

    const formData = new FormData();
    formData.append('image', selectedFile);

    const xhr = new XMLHttpRequest();
    xhr.open('POST', '/predict', true);

    xhr.upload.onprogress = (event) => {
      if (!event.lengthComputable) return;
      const pct = (event.loaded / event.total) * 100;
      setProgress(pct, 'Uploading…');
    };

    xhr.onloadstart = () => setProgress(5, 'Uploading…');

    xhr.onreadystatechange = () => {
      if (xhr.readyState === 4) {
        // Completed (success or error)
      }
    };

    xhr.onload = () => {
      try {
        const data = JSON.parse(xhr.responseText);

        if (xhr.status < 200 || xhr.status >= 300 || data.error) {
          setError(data.error || 'Prediction failed.');
          setLoading(false);
          setProgress(0, 'Ready');
          return;
        }

        const prediction = data.prediction;
        const confidence = Number(data.confidence);

        // For UI we show both values.
        const aiConf = prediction === 'AI Generated' ? confidence : 100 - confidence;
        const realConf = prediction === 'Real Image' ? confidence : 100 - confidence;

        aiValue.textContent = `${aiConf.toFixed(0)}%`;
        realValue.textContent = `${realConf.toFixed(0)}%`;
        meterFill.style.width = `${Math.max(aiConf, realConf)}%`;

        // Animated meter caption
        const label = prediction;
        meterCaption.textContent = `${label} • ${confidence.toFixed(0)}% confidence`;

        // Progress to complete
        setProgress(100, 'Done');

        resultsSection.hidden = false;
        drawFakeHeatmap(Math.floor(confidence));

      } catch (err) {
        setError('Unexpected response from server.');
      } finally {
        setLoading(false);
      }
    };

    xhr.onerror = () => {
      setError('Network error while uploading.');
      setLoading(false);
      setProgress(0, 'Ready');
    };

    xhr.send(formData);
  });

  // Reset
  resetBtn.addEventListener('click', () => {
    selectedFile = null;
    fileInput.value = '';

    previewImg.src = '';
    previewImg.hidden = true;
    previewPlaceholder.hidden = false;

    setError(null);
    resultsSection.hidden = true;
    setProgress(0, 'Ready');
    drawFakeHeatmap(0);

    enableControls(false);
  });

  // Initialize
  previewPlaceholder.hidden = false;
  enableControls(false);
  setProgress(0, 'Ready');
  drawFakeHeatmap(0);

  // Particles
  const particlesEl = document.getElementById('particles');
  if (particlesEl) {
    const reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (!reduce) {
      const count = Math.min(70, Math.max(20, Math.floor(window.innerWidth / 18)));
      const canvas = document.createElement('canvas');
      canvas.style.width = '100%';
      canvas.style.height = '100%';
      particlesEl.appendChild(canvas);

      const ctx = canvas.getContext('2d');

      let w = 0, h = 0;
      const dpr = Math.min(2, window.devicePixelRatio || 1);

      function resize() {
        w = window.innerWidth;
        h = window.innerHeight;
        canvas.width = Math.floor(w * dpr);
        canvas.height = Math.floor(h * dpr);
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      }
      window.addEventListener('resize', resize);
      resize();

      const particles = Array.from({ length: count }).map(() => {
        const x = Math.random() * w;
        const y = Math.random() * h;
        const r = 1 + Math.random() * 2.2;
        const vx = -0.15 + Math.random() * 0.3;
        const vy = -0.15 + Math.random() * 0.3;
        const hue = Math.random() > 0.5 ? 260 : 190;
        return { x, y, r, vx, vy, hue, a: 0.25 + Math.random() * 0.35 };
      });

      function tick() {
        ctx.clearRect(0, 0, w, h);
        particles.forEach(p => {
          p.x += p.vx;
          p.y += p.vy;
          if (p.x < -10) p.x = w + 10;
          if (p.x > w + 10) p.x = -10;
          if (p.y < -10) p.y = h + 10;
          if (p.y > h + 10) p.y = -10;

          ctx.beginPath();
          ctx.fillStyle = `hsla(${p.hue}, 90%, 65%, ${p.a})`;
          ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
          ctx.fill();
        });
        requestAnimationFrame(tick);
      }
      requestAnimationFrame(tick);
    }
  }
})();

