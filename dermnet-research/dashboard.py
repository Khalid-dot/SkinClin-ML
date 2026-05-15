#!/usr/bin/env python3
"""DermNet AI — Streamlit Admin Dashboard"""

import os, sys, io, warnings
warnings.filterwarnings('ignore')

import streamlit as st

# ── must be the very first st call ───────────────────────────────────────────
st.set_page_config(
    page_title='DermNet AI · Skin Analysis',
    page_icon='🔬',
    layout='wide',
    initial_sidebar_state='collapsed',
)

sys.path.insert(0, os.path.abspath(
    os.path.dirname(__file__)))

import torch
import numpy as np
from PIL import Image
import plotly.graph_objects as go
from collections import Counter
import onnxruntime as ort
from torchvision import transforms as T
from pytorch_grad_cam import GradCAMPlusPlus
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from src.models.convnext import ConvNeXtV2Classifier

# ── constants ─────────────────────────────────────────────────────────────────
CKPT_PATH  = '/home/nouman-ejaz/Documents/skin_analysis/bestckpt/epoch004_score78.5959.pt'
ONNX_PATH  = '/home/nouman-ejaz/Documents/skin_analysis/bestckpt/convnextv2_dermnet.onnx'
IMAGE_SIZE = 384
DEVICE     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

CLASS_NAMES = [
    'Acne and Rosacea',
    'Actinic Keratosis / BCC / Malignant Lesions',
    'Atopic Dermatitis',
    'Bullous Disease',
    'Cellulitis / Impetigo / Bacterial Infections',
    'Eczema',
    'Exanthems and Drug Eruptions',
    'Hair Loss / Alopecia',
    'Herpes / HPV / STDs',
    'Light Diseases / Pigmentation Disorders',
    'Lupus / Connective Tissue Diseases',
    'Melanoma / Nevi / Moles',
    'Nail Fungus / Nail Disease',
    'Poison Ivy / Contact Dermatitis',
    'Psoriasis / Lichen Planus',
    'Scabies / Lyme / Infestations',
    'Seborrheic Keratoses / Benign Tumors',
    'Systemic Disease',
    'Tinea / Ringworm / Candidiasis / Fungal',
    'Urticaria / Hives',
    'Vascular Tumors',
    'Vasculitis',
    'Warts / Molluscum / Viral Infections',
]

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

RANK_COLORS = ['#3b82f6', '#22c55e', '#f59e0b']
RANK_LABELS = ['TOP-1', 'TOP-2', 'TOP-3']

# ── CSS ───────────────────────────────────────────────────────────────────────
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

*, *::before, *::after {
    font-family: 'Inter', 'Segoe UI', system-ui, Arial, sans-serif !important;
    box-sizing: border-box;
}

/* ── base ── */
html, body { background: #060b14 !important; }

.stApp {
    background: #060b14 !important;
    color: #e8f0fe !important;
}

/* full-width zero-padding content area */
.block-container {
    padding: 0 !important;
    max-width: 100% !important;
}

/* hide streamlit chrome */
#MainMenu, footer, header { visibility: hidden !important; }
.stDeployButton { display: none !important; }
[data-testid="stToolbar"] { display: none !important; }
[data-testid="collapsedControl"] { display: none !important; }

/* scrollbar */
::-webkit-scrollbar { width: 6px; background: #0e1420; }
::-webkit-scrollbar-thumb { background: #1e2d45; border-radius: 3px; }

/* ── header ── */
.hq-header {
    background: linear-gradient(135deg, #080e1a 0%, #0c1526 60%, #0a1320 100%);
    border-bottom: 3px solid #3b82f6;
    padding: 0 40px;
    height: 88px;
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.hq-logo {
    display: flex;
    align-items: center;
    gap: 18px;
}
.hq-dot {
    width: 46px; height: 46px;
    background: linear-gradient(135deg, #3b82f6, #60a5fa);
    border-radius: 12px;
    display: flex; align-items: center; justify-content: center;
    font-size: 22px;
}
.hq-title {
    font-size: 28px;
    font-weight: 900;
    color: #f0f6ff;
    letter-spacing: 0.06em;
    margin: 0;
    line-height: 1;
}
.hq-subtitle {
    font-size: 12px;
    color: #4a6080;
    margin: 5px 0 0;
    letter-spacing: 0.04em;
    font-weight: 500;
}
.hq-right {
    display: flex;
    align-items: center;
    gap: 20px;
}
.hq-chip {
    background: rgba(59,130,246,0.15);
    border: 1px solid rgba(59,130,246,0.4);
    color: #60a5fa;
    font-size: 12px;
    font-weight: 700;
    padding: 6px 14px;
    border-radius: 20px;
    letter-spacing: 0.06em;
}
.hq-badge {
    background: linear-gradient(135deg, #1d4ed8, #3b82f6);
    color: white;
    font-size: 14px;
    font-weight: 800;
    padding: 10px 24px;
    border-radius: 8px;
    letter-spacing: 0.06em;
}

/* ── stat row ── */
.stat-row {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 14px;
    padding: 20px 32px 14px;
    background: #060b14;
}
.stat-card {
    background: #0e1520;
    border: 1px solid #1a2540;
    border-radius: 12px;
    padding: 18px 22px 16px;
    position: relative;
    overflow: hidden;
    transition: border-color 0.2s;
}
.stat-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: var(--cc);
    border-radius: 12px 12px 0 0;
}
.stat-icon {
    font-size: 20px;
    margin-bottom: 8px;
    opacity: 0.7;
}
.stat-value {
    font-size: 46px;
    font-weight: 900;
    color: var(--cc);
    line-height: 1;
    margin: 0 0 6px;
    letter-spacing: -0.02em;
}
.stat-value-sm {
    font-size: 22px;
    font-weight: 800;
    color: var(--cc);
    line-height: 1.2;
    margin: 0 0 6px;
    letter-spacing: -0.01em;
}
.stat-label {
    font-size: 10px;
    font-weight: 700;
    color: #3d5070;
    letter-spacing: 0.1em;
    text-transform: uppercase;
}

/* ── section bar ── */
.section-bar {
    padding: 10px 32px 10px;
    background: #060b14;
    border-top: 1px solid #101b2e;
    display: flex;
    align-items: center;
    gap: 14px;
    margin-top: 4px;
}
.section-title {
    font-size: 10px;
    font-weight: 800;
    color: #2a3f60;
    letter-spacing: 0.12em;
    text-transform: uppercase;
}
.section-pill {
    background: #101b2e;
    border-radius: 12px;
    padding: 3px 10px;
    font-size: 10px;
    color: #3d5070;
    font-weight: 600;
}

/* ── upload panel ── */
.upload-panel {
    background: #0e1520;
    border: 1px solid #1a2540;
    border-radius: 14px;
    margin: 0 32px 12px;
    padding: 28px 32px 20px;
}
.upload-heading {
    font-size: 16px;
    font-weight: 700;
    color: #c8d8f0;
    margin-bottom: 4px;
}
.upload-sub {
    font-size: 12px;
    color: #3d5070;
    margin-bottom: 16px;
    font-weight: 500;
}

/* file uploader override */
[data-testid="stFileUploader"] {
    background: #0a1220 !important;
    border: 2px dashed #1e3050 !important;
    border-radius: 10px !important;
    padding: 8px !important;
}
[data-testid="stFileUploader"] section {
    background: transparent !important;
    border: none !important;
    padding: 16px 8px !important;
}
[data-testid="stFileUploaderDropzone"] {
    background: transparent !important;
    border: none !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] div span {
    color: #e8f0fe !important;
    font-size: 16px !important;
    font-weight: 600 !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] div small {
    color: #4a6080 !important;
    font-size: 13px !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] div svg {
    fill: #3b82f6 !important;
    width: 36px !important;
    height: 36px !important;
}

/* ── buttons ── */
[data-testid="stBaseButton-secondary"],
[data-testid="stBaseButton-primary"],
.stButton button {
    font-size: 15px !important;
    font-weight: 700 !important;
    letter-spacing: 0.04em !important;
    border-radius: 8px !important;
    border: none !important;
    padding: 13px 24px !important;
    transition: opacity 0.15s !important;
    cursor: pointer !important;
}
.stButton button:hover { opacity: 0.88 !important; }

/* ── result cards ── */
.res-card {
    background: #0e1520;
    border: 1px solid #1a2540;
    border-radius: 14px;
    margin: 0 32px 18px;
    overflow: hidden;
}
.res-header {
    background: #0c1325;
    padding: 14px 24px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid #1a2540;
}
.res-filename {
    font-size: 15px;
    font-weight: 700;
    color: #c8d8f0;
    display: flex;
    align-items: center;
    gap: 10px;
}
.res-badge {
    padding: 7px 18px;
    border-radius: 7px;
    font-size: 13px;
    font-weight: 800;
    color: white;
    letter-spacing: 0.03em;
}
.res-body {
    padding: 20px 24px 16px;
}
.rank-chip {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 5px 10px;
    border-radius: 6px;
    font-size: 12px;
    font-weight: 800;
    color: white;
    margin-bottom: 6px;
    letter-spacing: 0.04em;
}
.img-lbl {
    text-align: center;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.1em;
    color: #3d5070;
    text-transform: uppercase;
    margin-top: 5px;
}
.img-lbl-col {
    text-align: center;
    font-size: 11px;
    font-weight: 700;
    margin-top: 5px;
}

/* ── placeholder ── */
.placeholder {
    text-align: center;
    padding: 100px 0 80px;
}
.placeholder-icon {
    font-size: 64px;
    margin-bottom: 20px;
    opacity: 0.3;
}
.placeholder-title {
    font-size: 20px;
    font-weight: 700;
    color: #1e2d45;
    margin-bottom: 10px;
}
.placeholder-sub {
    font-size: 14px;
    color: #172030;
    font-weight: 500;
}

/* ── progress bar ── */
[data-testid="stProgressBar"] > div {
    background: #0e1520 !important;
    border-radius: 4px !important;
    height: 8px !important;
}
[data-testid="stProgressBar"] > div > div {
    background: linear-gradient(90deg, #1d4ed8, #3b82f6, #60a5fa) !important;
    border-radius: 4px !important;
}

/* ── error card ── */
.err-card {
    background: #1a0e0e;
    border: 1px solid #3d1a1a;
    border-left: 4px solid #ef4444;
    border-radius: 10px;
    margin: 0 32px 14px;
    padding: 16px 24px;
    font-size: 14px;
    color: #f87171;
    font-weight: 600;
}

/* Plotly chart bg */
.js-plotly-plot .plotly {
    background: transparent !important;
}

/* spinner text */
[data-testid="stSpinner"] p {
    color: #4a6080 !important;
    font-size: 14px !important;
}

</style>
"""

# ── preprocessing ─────────────────────────────────────────────────────────────
preprocess = T.Compose([
    T.Resize(int(IMAGE_SIZE * 1.125), interpolation=T.InterpolationMode.BICUBIC),
    T.CenterCrop(IMAGE_SIZE),
    T.ToTensor(),
    T.Normalize(mean=MEAN, std=STD),
])


@st.cache_resource(show_spinner=False)
def load_models():
    model = ConvNeXtV2Classifier(num_classes=23, pretrained=False)
    ckpt  = torch.load(CKPT_PATH, map_location='cpu')
    model.load_state_dict(ckpt.get('model_state', ckpt))
    model.eval()
    sess = ort.InferenceSession(
        ONNX_PATH,
        providers=['CUDAExecutionProvider', 'CPUExecutionProvider'],
    )
    return model, sess


def process_image(pil_img, pt_model, ort_sess) -> dict:
    tensor = preprocess(pil_img).unsqueeze(0)
    logits = ort_sess.run(['logits'], {'image': tensor.numpy()})[0]
    probs  = torch.tensor(logits).softmax(dim=-1)[0]
    top3p, top3i = probs.topk(3)

    display = np.array(
        pil_img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BICUBIC),
        dtype=np.float32,
    ) / 255.0

    overlays = []
    with GradCAMPlusPlus(
        model=pt_model,
        target_layers=[pt_model.backbone.stages[-1]],
    ) as cam:
        td = tensor.to(DEVICE)
        for rank in range(3):
            g = cam(td, [ClassifierOutputTarget(int(top3i[rank]))])[0]
            overlays.append(show_cam_on_image(display, g, use_rgb=True))

    # Store image as bytes so it survives session state
    buf = io.BytesIO()
    pil_img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BICUBIC).save(buf, 'JPEG', quality=92)

    return {
        'img_bytes': buf.getvalue(),
        'top3_idx':  top3i.tolist(),
        'top3_prob': top3p.tolist(),
        'overlays':  [ov.astype(np.uint8) for ov in overlays],
    }


def make_ddx_chart(indices: list, probs: list) -> go.Figure:
    labels = [CLASS_NAMES[i] for i in indices]
    scores = [p * 100 for p in probs]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=scores,
        y=labels,
        orientation='h',
        marker=dict(
            color=RANK_COLORS[:len(indices)],
            line=dict(width=0),
            opacity=0.92,
        ),
        text=[f'<b>{s:.1f}%</b>' for s in scores],
        textposition='outside',
        textfont=dict(size=16, color='#e8f0fe', family='Inter, Arial Black'),
        width=0.52,
        hovertemplate='<b>%{y}</b><br>Confidence: %{x:.1f}%<extra></extra>',
    ))

    fig.update_layout(
        paper_bgcolor='#0e1520',
        plot_bgcolor='#0e1520',
        xaxis=dict(
            range=[0, 125],
            tickfont=dict(color='#3d5070', size=12, family='Inter, Arial'),
            gridcolor='#1a2540',
            gridwidth=1,
            zeroline=False,
            title=dict(
                text='Confidence (%)',
                font=dict(color='#3d5070', size=12, family='Inter, Arial'),
                standoff=10,
            ),
        ),
        yaxis=dict(
            tickfont=dict(color='#c8d8f0', size=13, family='Inter, Arial'),
            categoryorder='array',
            categoryarray=labels[::-1],
            automargin=True,
        ),
        margin=dict(l=10, r=110, t=50, b=40),
        height=260,
        title=dict(
            text='<b>Differential Diagnosis (DDX)</b>',
            font=dict(color='#c8d8f0', size=15, family='Inter, Arial'),
            x=0.01, xanchor='left', y=0.97, yanchor='top',
        ),
        shapes=[dict(
            type='line', x0=50, x1=50, y0=-0.5, y1=len(indices) - 0.5,
            line=dict(color='#ef4444', width=1.5, dash='dot'),
        )],
        annotations=[dict(
            x=50.5, y=len(indices) - 0.5,
            text='50%', showarrow=False,
            font=dict(color='#ef4444', size=11),
            xanchor='left', yanchor='top',
        )],
        showlegend=False,
        hoverlabel=dict(
            bgcolor='#1a2540',
            bordercolor='#3b82f6',
            font=dict(color='white', size=13),
        ),
    )
    return fig


def _conf_color(conf: float) -> str:
    if conf >= 70: return '#22c55e'
    if conf >= 40: return '#f59e0b'
    return '#ef4444'


def _stat(label: str, value, color: str, icon: str, big=True) -> str:
    cls = 'stat-value' if big else 'stat-value-sm'
    return f"""
<div class="stat-card" style="--cc:{color}">
    <div class="stat-icon">{icon}</div>
    <div class="{cls}">{value}</div>
    <div class="stat-label">{label}</div>
</div>"""


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    st.markdown(CSS, unsafe_allow_html=True)

    # ── header ────────────────────────────────────────────────────────────────
    device_label = 'CUDA' if torch.cuda.is_available() else 'CPU'
    st.markdown(f"""
    <div class="hq-header">
        <div class="hq-logo">
            <div class="hq-dot">🔬</div>
            <div>
                <div class="hq-title">DERMNET  AI</div>
                <div class="hq-subtitle">
                    Skin Disease Analysis System &nbsp;·&nbsp;
                    ConvNeXt V2-Large 196M params &nbsp;·&nbsp;
                    23 Dermatological Classes &nbsp;·&nbsp;
                    GradCAM++ Explainability
                </div>
            </div>
        </div>
        <div class="hq-right">
            <div class="hq-chip">⚡ {device_label}</div>
            <div class="hq-chip">ONNX Runtime</div>
            <div class="hq-badge">VAL &nbsp;TOP-1 &nbsp; 81.7 %</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── models ────────────────────────────────────────────────────────────────
    with st.spinner('Loading ConvNeXt V2-Large & ONNX session …'):
        pt_model, ort_sess = load_models()

    # ── session state ─────────────────────────────────────────────────────────
    if 'results' not in st.session_state:
        st.session_state.results = []

    results = st.session_state.results
    ok      = [r for r in results if 'error' not in r]

    # ── stat cards ────────────────────────────────────────────────────────────
    n_img    = len(ok)
    avg_conf = f"{np.mean([r['top3_prob'][0]*100 for r in ok]):.1f}%" if ok else '—'
    names    = [CLASS_NAMES[r['top3_idx'][0]] for r in ok]
    unique   = str(len(set(names))) if names else '—'
    common   = Counter(names).most_common(1)[0][0] if names else '—'
    if len(common) > 18: common = common[:18] + '…'
    high_c   = str(sum(1 for r in ok if r['top3_prob'][0] * 100 > 70)) if ok else '0'

    st.markdown(f"""
    <div class="stat-row">
        {_stat('Images Loaded', n_img, '#3b82f6', '🖼', big=True)}
        {_stat('Avg Confidence', avg_conf, '#22c55e', '📊', big=True)}
        {_stat('Unique Diagnoses', unique, '#f59e0b', '🧬', big=True)}
        {_stat('Leading Diagnosis', common, '#a855f7', '🏆', big=False)}
        {_stat('High Conf  > 70 %', high_c, '#06b6d4', '✅', big=True)}
    </div>
    """, unsafe_allow_html=True)

    # ── upload zone ───────────────────────────────────────────────────────────
    st.markdown('<div class="upload-panel">', unsafe_allow_html=True)
    st.markdown("""
    <div class="upload-heading">Upload Skin Images for Analysis</div>
    <div class="upload-sub">
        Drag &amp; drop or click to browse &nbsp;·&nbsp;
        Accepted: JPG · PNG · BMP · TIFF · WEBP &nbsp;·&nbsp;
        Maximum 10 files
    </div>
    """, unsafe_allow_html=True)

    uploaded = st.file_uploader(
        label='skin_images',
        type=['jpg', 'jpeg', 'png', 'bmp', 'tiff', 'webp'],
        accept_multiple_files=True,
        label_visibility='collapsed',
    )
    st.markdown('</div>', unsafe_allow_html=True)

    # ── action buttons ────────────────────────────────────────────────────────
    b1, b2, b3 = st.columns([3, 1.2, 4])
    with b1:
        run = st.button('  ▶  RUN FULL ANALYSIS',
                        use_container_width=True, type='primary')
    with b2:
        clear = st.button('  ✕  CLEAR ALL',
                          use_container_width=True)
    with b3:
        if uploaded:
            n = min(len(uploaded), 10)
            st.markdown(
                f'<p style="color:#4a6080;font-size:13px;font-weight:600;'
                f'padding-top:14px;margin:0;">'
                f'📁 &nbsp;{n} file{"s" if n>1 else ""} selected &nbsp;·&nbsp; '
                f'GradCAM++ · Top-3 DDX · Confidence scores</p>',
                unsafe_allow_html=True,
            )

    if clear:
        st.session_state.results = []
        st.rerun()

    if run:
        if not uploaded:
            st.warning('Please upload at least one image first.', icon='⚠️')
        else:
            files = list(uploaded)[:10]
            st.session_state.results = []

            prog_bar = st.progress(0.0)
            prog_txt = st.empty()
            out = []

            for i, f in enumerate(files):
                prog_txt.markdown(
                    f'<p style="color:#4a6080;font-size:13px;font-weight:600;">'
                    f'Processing {f.name} &nbsp;({i+1} / {len(files)}) …</p>',
                    unsafe_allow_html=True,
                )
                prog_bar.progress(i / len(files))
                try:
                    pil_img = Image.open(f).convert('RGB')
                    res = process_image(pil_img, pt_model, ort_sess)
                    res['name'] = f.name
                except Exception as e:
                    res = {'name': f.name, 'error': str(e)}
                out.append(res)

            prog_bar.progress(1.0)
            prog_txt.markdown(
                f'<p style="color:#22c55e;font-size:13px;font-weight:700;">'
                f'✓ Analysis complete — {len(out)} image{"s" if len(out)>1 else ""} processed</p>',
                unsafe_allow_html=True,
            )
            st.session_state.results = out
            st.rerun()

    # ── results ───────────────────────────────────────────────────────────────
    results = st.session_state.results

    if not results:
        st.markdown("""
        <div class="placeholder">
            <div class="placeholder-icon">🔬</div>
            <div class="placeholder-title">
                Upload images and click RUN FULL ANALYSIS
            </div>
            <div class="placeholder-sub">
                Results appear here — original image · GradCAM++ overlays ·
                differential diagnosis chart · confidence scores
            </div>
        </div>
        """, unsafe_allow_html=True)
        return

    # section header
    n_res = len(results)
    st.markdown(f"""
    <div class="section-bar">
        <span class="section-title">Analysis Results</span>
        <span class="section-pill">{n_res} image{"s" if n_res>1 else ""}</span>
        <span class="section-pill">GradCAM++ · Top-3 DDX</span>
    </div>
    """, unsafe_allow_html=True)

    for res in results:
        _render_card(res)


def _render_card(res: dict):
    name = res.get('name', 'unknown')

    if 'error' in res:
        st.markdown(f"""
        <div class="err-card">
            ✕ &nbsp; <b>{name}</b> &nbsp;—&nbsp; {res['error']}
        </div>
        """, unsafe_allow_html=True)
        return

    top1_name = CLASS_NAMES[res['top3_idx'][0]]
    top1_conf = res['top3_prob'][0] * 100
    cc        = _conf_color(top1_conf)

    st.markdown(f"""
    <div class="res-card">
        <div class="res-header">
            <div class="res-filename">
                <span style="font-size:18px;">📷</span> {name}
            </div>
            <div class="res-badge" style="background:{cc};">
                {top1_name} &nbsp; {top1_conf:.1f}%
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── image + overlays + chart ───────────────────────────────────────────────
    with st.container():
        c_orig, c1, c2, c3, c_chart = st.columns(
            [1.05, 1, 1, 1, 2.6], gap='small'
        )

        orig_img = Image.open(io.BytesIO(res['img_bytes']))

        # original
        with c_orig:
            st.markdown('<div style="padding: 0 4px 0 36px;">', unsafe_allow_html=True)
            st.image(orig_img, use_container_width=True)
            st.markdown('<div class="img-lbl">ORIGINAL</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        # GradCAM++ overlays
        for rank, col in enumerate([c1, c2, c3]):
            with col:
                ov_img   = Image.fromarray(res['overlays'][rank])
                cls_name = CLASS_NAMES[res['top3_idx'][rank]]
                prob_v   = res['top3_prob'][rank] * 100
                rc       = RANK_COLORS[rank]
                short    = cls_name[:22] + ('…' if len(cls_name) > 22 else '')

                st.markdown(
                    f'<div class="rank-chip" style="background:{rc}15;'
                    f'border:1px solid {rc}55;">'
                    f'<span style="color:{rc};">{RANK_LABELS[rank]}</span>'
                    f'<span style="color:{rc};font-size:13px;">{prob_v:.1f}%</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                st.image(ov_img, use_container_width=True)
                st.markdown(
                    f'<div class="img-lbl-col" style="color:{rc};">{short}</div>',
                    unsafe_allow_html=True,
                )

        # DDX chart
        with c_chart:
            st.markdown('<div style="padding: 0 28px 0 8px;">', unsafe_allow_html=True)
            fig = make_ddx_chart(res['top3_idx'], res['top3_prob'])
            st.plotly_chart(
                fig, use_container_width=True,
                config={'displayModeBar': False, 'staticPlot': False},
            )
            st.markdown('</div>', unsafe_allow_html=True)

    # card bottom gap
    st.markdown('<div style="height:6px;"></div>', unsafe_allow_html=True)


if __name__ == '__main__':
    main()
