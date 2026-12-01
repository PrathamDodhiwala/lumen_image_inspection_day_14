import io
import json
from datetime import datetime
from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageDraw, ImageFilter, ImageOps, UnidentifiedImageError

st.set_page_config(page_title="LUMEN | Image Inspection", page_icon="📷", layout="wide", initial_sidebar_state="expanded")

BG = "#10141B"
PANEL = "#1B222C"
TEXT = "#F5F7FA"
MUTED = "#B5C0CD"
AMBER = "#FFB85C"
BLUE = "#74B8D6"
GREEN = "#82D6AD"
RED = "#FF8E87"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
html,body,[class*="css"],.stApp{font-family:'DM Sans',sans-serif}
.stApp{background:#10141B;color:#F5F7FA}
[data-testid="stSidebar"]{background:#171D26;border-right:1px solid #35404C}
[data-testid="stSidebar"] *{color:#F5F7FA!important}
[data-testid="stSidebar"] [data-baseweb="radio"] label{color:#F5F7FA!important;font-size:15px!important}
[data-testid="stSidebar"] [data-baseweb="radio"] label p{color:#F5F7FA!important}
.block-container{max-width:1510px;padding-top:1.8rem}
h1,h2,h3,p,label{color:#F5F7FA}
[data-testid="stWidgetLabel"] p{color:#E7EDF4!important;font-weight:600!important}
[data-baseweb="select"]>div,[data-baseweb="input"]>div,textarea{background:#242D39!important;color:#F5F7FA!important;border-color:#526071!important}
input,textarea,[data-baseweb="select"] *{color:#F5F7FA!important;-webkit-text-fill-color:#F5F7FA!important}
input::placeholder,textarea::placeholder{color:#B5C0CD!important;-webkit-text-fill-color:#B5C0CD!important}
[data-testid="stFileUploader"]{background:#1B222C;border-radius:12px;padding:12px}
[data-testid="stAlert"] p{color:#17212B!important}
[data-testid="stAlert"]{border-radius:10px}
.stButton button,.stDownloadButton button{background:#FFB85C;color:#17212B!important;border:0;border-radius:9px;font-weight:800;min-height:42px}
.stButton button:hover,.stDownloadButton button:hover{background:#FFD59C;color:#17212B!important}
[data-testid="stTabs"] button{color:#D8E0EA!important}
[data-testid="stTabs"] button[aria-selected="true"]{color:#FFB85C!important}
.kicker{font-size:11px;letter-spacing:2.5px;color:#FFB85C;font-weight:800;text-transform:uppercase}
.hero{font-family:'Space Grotesk',sans-serif;font-size:clamp(36px,4.4vw,62px);font-weight:700;letter-spacing:-2.6px;line-height:1.04;margin:10px 0}
.desc{font-size:14px;color:#B5C0CD;max-width:780px;line-height:1.7;margin-bottom:23px}
.panel{background:#1B222C;border:1px solid #34404E;border-radius:15px;padding:18px;margin-bottom:12px}
.metric-label{color:#B5C0CD;font-size:11px;font-weight:700;letter-spacing:1.1px;text-transform:uppercase}
.metric-value{color:#F5F7FA;font-family:'Space Grotesk',sans-serif;font-size:30px;font-weight:700;margin:8px 0}
.metric-note{color:#B5C0CD;font-size:11px}
.section{font-family:'Space Grotesk',sans-serif;font-size:22px;font-weight:700;margin:22px 0 13px}
.tag{display:inline-block;color:#FFB85C;border:1px solid #866B48;background:#30291F;padding:7px 11px;border-radius:100px;font-size:11px;font-weight:700}
[data-testid="stDataFrame"]{border:1px solid #34404E;border-radius:10px}
hr{border-color:#34404E}
</style>
""", unsafe_allow_html=True)


def make_demo():
    """Deterministic artificial test chart with detail and gradients."""
    w, h = 1000, 640
    x = np.linspace(0, 1, w)[None, :]
    y = np.linspace(0, 1, h)[:, None]
    r = np.broadcast_to(28 + 95*x + 22*y, (h, w))
    g = np.broadcast_to(45 + 90*y + 18*x, (h, w))
    b = np.broadcast_to(68 + 75*x + 42*y, (h, w))
    a = np.stack([r,g,b],axis=-1).clip(0,255).astype('uint8')
    im = Image.fromarray(a,'RGB')
    d = ImageDraw.Draw(im)
    for i in range(12):
        cx = 80 + i*72
        d.ellipse((cx,140,cx+50,190),fill=(235-i*9,185+i*3,90+i*8),outline=(255,255,255),width=3)
    for i in range(25):
        d.line((75+i*32,290,75+i*32,510),fill=(220,230,238) if i%2 else (28,35,47),width=3)
    d.rectangle((60,55,940,585),outline=(240,243,246),width=4)
    d.text((80,85),'LUMEN / OPTICAL TEST CHART',fill=(255,255,255))
    d.text((80,550),'SYNTHETIC IMAGE - NOT A CAMERA CAPTURE',fill=(255,255,255))
    return im


def analyse(im, edge_threshold=18.0):
    rgb = np.asarray(im.convert('RGB'), dtype=np.float32)
    gray = 0.299*rgb[:,:,0] + 0.587*rgb[:,:,1] + 0.114*rgb[:,:,2]
    brightness = float(gray.mean())
    contrast = float(gray.std())
    dark = float(np.mean(gray < 35)*100)
    bright = float(np.mean(gray > 220)*100)
    # Absolute horizontal and vertical differences; simple gradient proxy.
    dx = np.abs(np.diff(gray,axis=1))
    dy = np.abs(np.diff(gray,axis=0))
    edge_density = float((np.mean(dx > edge_threshold)+np.mean(dy > edge_threshold))/2*100)
    sharpness = float((np.mean(dx**2)+np.mean(dy**2))/2)
    edge = np.zeros_like(gray)
    edge[:,1:] += np.abs(np.diff(gray,axis=1))/2
    edge[1:,:] += np.abs(np.diff(gray,axis=0))/2
    edge_img = Image.fromarray(np.clip(edge*3,0,255).astype('uint8'),'L')
    gray_img = Image.fromarray(gray.clip(0,255).astype('uint8'),'L')
    flags = []
    if brightness < 65: flags.append('Potential underexposure')
    if brightness > 195: flags.append('Potential overexposure')
    if dark > 35: flags.append('Large dark-region fraction')
    if bright > 35: flags.append('Large bright-region fraction')
    if contrast < 25: flags.append('Low global contrast')
    if sharpness < 40: flags.append('Low gradient energy / possible blur')
    return dict(brightness=brightness,contrast=contrast,dark_percent=dark,bright_percent=bright,
                edge_density=edge_density,sharpness=sharpness,flags=flags),gray_img,edge_img,rgb,gray


def metric(label,value,note):
    st.markdown(f'<div class="panel"><div class="metric-label">{escape(label)}</div><div class="metric-value">{escape(value)}</div><div class="metric-note">{escape(note)}</div></div>',unsafe_allow_html=True)


def plot_style(fig,height=350):
    fig.update_layout(height=height,paper_bgcolor=PANEL,plot_bgcolor=PANEL,font=dict(color=TEXT,family='DM Sans'),
                      margin=dict(l=25,r=20,t=30,b=25),xaxis=dict(gridcolor='#34404E'),yaxis=dict(gridcolor='#34404E'))
    return fig


def png_bytes(image):
    output=io.BytesIO()
    image.save(output,format='PNG')
    return output.getvalue()


st.sidebar.markdown('## 📷 LUMEN')
st.sidebar.caption('IMAGE INTELLIGENCE / DAY 14')
st.sidebar.divider()
page=st.sidebar.radio('WORKSPACE',['Inspection Studio','Pixel Laboratory','Report & Export','Methodology'])
st.sidebar.divider()
source=st.sidebar.radio('IMAGE SOURCE',['Built-in test chart','Upload image'])
original=None
if source=='Built-in test chart':
    original=make_demo()
else:
    upload=st.sidebar.file_uploader('Choose JPG or PNG',type=['jpg','jpeg','png'])
    if upload:
        try:
            original=Image.open(upload)
            original.load()
            original=ImageOps.exif_transpose(original).convert('RGB')
        except (UnidentifiedImageError,OSError,ValueError) as exc:
            st.error(f'Unable to open this image: {exc}')
            st.stop()

st.sidebar.divider()
st.sidebar.markdown('### INSPECTION SETTINGS')
max_dim=st.sidebar.slider('Analysis resolution (longest side)',400,1800,1000,200)
edge_threshold=st.sidebar.slider('Edge detection sensitivity',5,50,18,1,help='Lower thresholds count more pixel gradients as edges.')
st.sidebar.caption('Thresholds are illustrative. Results are not calibrated camera-quality scores.')

if original is None:
    st.markdown('<div class="kicker">IMAGE INPUT / 001</div><div class="hero">Bring your image into focus.</div>',unsafe_allow_html=True)
    st.info('Upload a JPG or PNG in the sidebar, or switch to the built-in test chart.')
    st.stop()

im=original.copy().convert('RGB')
im.thumbnail((max_dim,max_dim),Image.Resampling.LANCZOS)
metrics,gray_img,edge_img,rgb,gray=analyse(im,edge_threshold)
flags=metrics['flags']
status='REVIEW SUGGESTED' if flags else 'NO HEURISTIC FLAGS'

if page=='Inspection Studio':
    st.markdown('<div class="kicker">OPTICAL INTELLIGENCE / 001</div><div class="hero">See beyond the image.</div><div class="desc">Inspect tonal balance, contrast, sharpness proxies and edge detail in one focused workspace. Every measurement is calculated directly from the pixels.</div>',unsafe_allow_html=True)
    st.markdown(f'<span class="tag">● {status}</span> &nbsp; <span class="tag">{im.width} × {im.height} ANALYSIS PIXELS</span>',unsafe_allow_html=True)
    st.write('')
    a,b,c,d=st.columns(4)
    with a: metric('Mean brightness',f"{metrics['brightness']:.1f} / 255",'Average grayscale intensity')
    with b: metric('Global contrast',f"{metrics['contrast']:.1f}",'Standard deviation of intensity')
    with c: metric('Gradient energy',f"{metrics['sharpness']:.1f}",'Higher often means more local detail')
    with d: metric('Edge density',f"{metrics['edge_density']:.1f}%",'Gradient pixels above threshold')
    left,right=st.columns([1.6,1])
    with left:
        st.markdown('<div class="section">Image inspection canvas</div>',unsafe_allow_html=True)
        st.image(im,use_container_width=True,caption='Analysed image (resized for performance)')
    with right:
        st.markdown('<div class="section">Inspection findings</div>',unsafe_allow_html=True)
        if flags:
            for flag in flags: st.warning(flag)
        else:
            st.success('No thresholds were triggered. This does not guarantee photographic quality.')
        st.markdown('<div class="section">Exposure distribution</div>',unsafe_allow_html=True)
        fig=go.Figure()
        fig.add_trace(go.Bar(x=['Dark <35','Midtones','Bright >220'],
                             y=[metrics['dark_percent'],100-metrics['dark_percent']-metrics['bright_percent'],metrics['bright_percent']],
                             marker_color=[BLUE,AMBER,RED]))
        fig.update_layout(yaxis_title='Pixels (%)',showlegend=False)
        st.plotly_chart(plot_style(fig,280),use_container_width=True)

elif page=='Pixel Laboratory':
    st.markdown('<div class="kicker">PIXEL LAB / 002</div><div class="hero">Every pixel tells a story.</div><div class="desc">Explore grayscale structure, edge response and the distribution of red, green and blue channel intensities.</div>',unsafe_allow_html=True)
    c1,c2,c3=st.columns(3)
    with c1: st.image(im,caption='Original RGB',use_container_width=True)
    with c2: st.image(gray_img,caption='Grayscale',use_container_width=True)
    with c3: st.image(edge_img,caption='Gradient response (enhanced)',use_container_width=True)
    st.markdown('<div class="section">RGB channel histograms</div>',unsafe_allow_html=True)
    fig=go.Figure()
    for i,name,color in [(0,'Red','#FF8E87'),(1,'Green','#82D6AD'),(2,'Blue','#74B8D6')]:
        hist,_=np.histogram(rgb[:,:,i],bins=64,range=(0,256))
        fig.add_trace(go.Scatter(x=np.linspace(2,254,64),y=hist,mode='lines',name=name,line=dict(color=color,width=2)))
    fig.update_layout(xaxis_title='Pixel intensity (0–255)',yaxis_title='Pixel count',hovermode='x unified')
    st.plotly_chart(plot_style(fig,390),use_container_width=True)
    st.markdown('<div class="section">Grayscale distribution</div>',unsafe_allow_html=True)
    counts,bins=np.histogram(gray,bins=64,range=(0,256))
    fig=go.Figure(go.Bar(x=(bins[:-1]+bins[1:])/2,y=counts,marker_color=AMBER))
    fig.update_layout(xaxis_title='Intensity',yaxis_title='Pixel count')
    st.plotly_chart(plot_style(fig,290),use_container_width=True)

elif page=='Report & Export':
    st.markdown('<div class="kicker">REPORTING / 003</div><div class="hero">Turn pixels into evidence.</div><div class="desc">Review calculated measurements and export your image inspection results.</div>',unsafe_allow_html=True)
    report={
        'application':'LUMEN Image Inspection Studio',
        'created_at':datetime.now().isoformat(timespec='seconds'),
        'source':source,
        'original_dimensions':list(original.size),
        'analysis_dimensions':list(im.size),
        'edge_threshold':edge_threshold,
        'status':status,
        'metrics':{k:v for k,v in metrics.items() if k!='flags'},
        'flags':flags,
        'disclaimer':'Heuristic inspection only; thresholds are illustrative and not calibrated.'
    }
    df=pd.DataFrame([{'Metric':k.replace('_',' ').title(),'Value':round(v,3)} for k,v in report['metrics'].items()])
    st.dataframe(df,hide_index=True,use_container_width=True)
    st.markdown('**Findings:** '+('; '.join(flags) if flags else 'No heuristic thresholds triggered'))
    c1,c2,c3=st.columns(3)
    with c1: st.download_button('Download JSON report',json.dumps(report,indent=2).encode(),'lumen_report.json','application/json',use_container_width=True)
    with c2: st.download_button('Download grayscale PNG',png_bytes(gray_img),'lumen_grayscale.png','image/png',use_container_width=True)
    with c3: st.download_button('Download edge-response PNG',png_bytes(edge_img),'lumen_edges.png','image/png',use_container_width=True)
    st.download_button('Download metrics CSV',df.to_csv(index=False).encode(),'lumen_metrics.csv','text/csv')

else:
    st.markdown('<div class="kicker">METHOD NOTES / 004</div><div class="hero">Understand the measurements.</div><div class="desc">LUMEN is a transparent image-processing demonstration, not a trained computer vision classifier.</div>',unsafe_allow_html=True)
    for title,body in [
        ('Brightness','Mean luminance using weighted RGB values: 0.299R + 0.587G + 0.114B.'),
        ('Contrast','Standard deviation of grayscale pixel intensities across the image.'),
        ('Gradient energy','Mean squared horizontal and vertical differences. This is a rough detail proxy, not a calibrated blur detector.'),
        ('Edge density','Percentage of neighbouring-pixel differences above the selected threshold.'),
        ('Exposure fractions','Percentage of grayscale pixels below 35 or above 220. These thresholds are illustrative.'),
        ('Limitations','Texture, noise, resolution, and image content affect sharpness and edge metrics. A low-detail image may be intentional. No claims of defect detection accuracy are made.')
    ]:
        st.markdown(f'<div class="panel"><strong>{escape(title)}</strong><p style="color:#B5C0CD;margin:8px 0 0">{escape(body)}</p></div>',unsafe_allow_html=True)

st.divider()
st.caption('LUMEN / DAY 14 OF 60 · COMPUTER VISION & IMAGE PROCESSING · OFFLINE ANALYSIS')
