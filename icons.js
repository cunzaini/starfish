window.StarfishSim = window.StarfishSim || {};

(() => {
  const S = window.StarfishSim;

  S.ARM_COLORS = {
    vcd: "#d97757",
    m3id: "#25a98f",
    avisc: "#2e9fc9",
    none: "#858ad7",
  };

  // 中枢 & 品牌圆润海星图标：圆润五星臂 + 腕脊质感圆点 + 居中决策眼 (eye)
  S.STARFISH_LOGO_SVG =
    '<svg class="star-svg" viewBox="0 0 44 44" aria-hidden="true">' +
    '<g class="star-shape">' +
    '<path fill="currentColor" stroke="currentColor" stroke-width="4.8" stroke-linejoin="round" d="M22 6.5L26.3 16.0L36.7 17.2L29.0 24.3L31.1 34.5L22 29.4L12.9 34.5L15.0 24.3L7.3 17.2L17.7 16.0Z"/>' +
    '<circle fill="var(--card)" opacity=".85" cx="22" cy="11.5" r="1.25"/>' +
    '<circle fill="var(--card)" opacity=".85" cx="32" cy="18.8" r="1.25"/>' +
    '<circle fill="var(--card)" opacity=".85" cx="28.2" cy="30.5" r="1.25"/>' +
    '<circle fill="var(--card)" opacity=".85" cx="15.8" cy="30.5" r="1.25"/>' +
    '<circle fill="var(--card)" opacity=".85" cx="12" cy="18.8" r="1.25"/>' +
    '<circle fill="var(--card)" cx="19.1" cy="21.5" r="2.1"/>' +
    '<circle fill="var(--card)" cx="24.9" cy="21.5" r="2.1"/>' +
    '<circle fill="currentColor" cx="19.4" cy="21.5" r="1.0"/>' +
    '<circle fill="currentColor" cx="24.6" cy="21.5" r="1.0"/>' +
    "</g></svg>";

  // 飞行小海星载体：前臂指向 (0,0) 处数据包光点，滑行时随轨迹左右轻量摇摆
  S.STARFISH_FLIER_SVG =
    '<g class="rt-lift"><g class="star-body">' +
    '<path class="body" d="M-3.6 0L-8.8 2.4L-9.4 8.0L-13.2 3.8L-18.8 4.9L-16.0 0L-18.8 -4.9L-13.2 -3.8L-9.4 -8.0L-8.8 -2.4Z"/>' +
    '<circle class="dot-m" cx="-6.8" cy="0" r="0.75"/>' +
    '<circle class="dot-m" cx="-10.4" cy="4.8" r="0.75"/>' +
    '<circle class="dot-m" cx="-16.1" cy="3.0" r="0.75"/>' +
    '<circle class="dot-m" cx="-16.1" cy="-3.0" r="0.75"/>' +
    '<circle class="dot-m" cx="-10.4" cy="-4.8" r="0.75"/>' +
    '<circle class="eye-sclera" cx="-10.2" cy="-1.5" r="1.2"/>' +
    '<circle class="eye-sclera" cx="-10.2" cy="1.5" r="1.2"/>' +
    '<circle class="eye-pupil" cx="-9.8" cy="-1.5" r="0.6"/>' +
    '<circle class="eye-pupil" cx="-9.8" cy="1.5" r="0.6"/>' +
    "</g></g>";

  const w = (inner) => `<svg viewBox="0 0 24 24" aria-hidden="true">${inner}</svg>`;
  S.ARM_ICONS = {
    vcd: w('<rect x="3" y="3" width="18" height="18" rx="5" fill="none" stroke="currentColor" stroke-width="1.9"/><circle cx="9" cy="9" r="1.4" fill="currentColor"/><circle cx="15" cy="10" r="1.1" fill="currentColor"/><circle cx="10" cy="15" r="1.2" fill="currentColor"/><circle cx="15.5" cy="15.5" r="1.5" fill="currentColor"/>'),
    m3id: w('<rect x="3" y="5" width="18" height="14" rx="4" fill="none" stroke="currentColor" stroke-width="1.9"/><path d="M7 10h6M7 14h10" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"/><path d="M15 8.5l2.5 2.5" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"/>'),
    avisc: w('<path d="M3 12s3.5-6 9-6 9 6 9 6-3.5 6-9 6-9-6-9-6Z" fill="none" stroke="currentColor" stroke-width="1.9"/><circle cx="12" cy="12" r="2.6" fill="currentColor"/>'),
    none: w('<circle cx="12" cy="12" r="8.5" fill="none" stroke="currentColor" stroke-width="1.9"/><path d="M8.5 12.2l2.4 2.4 4.8-5" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'),
  };
  S.SCENE_SVGS = {
    table: '<svg viewBox="0 0 220 112" aria-label="餐桌美食场景：面包、玉米、肉类与新鲜蔬菜，无人">' +
      '<rect width="220" height="112" fill="#f3ebe1"/><rect x="12" y="54" width="196" height="46" rx="10" fill="#c79565"/>' +
      '<ellipse cx="56" cy="70" rx="22" ry="12" fill="#e9b86b" stroke="#9e642e" stroke-width="1.5"/>' +
      '<path d="M46 66l4 6M56 64l3 7M66 66l3 6" stroke="#9e642e" stroke-width="1.4" stroke-linecap="round"/>' +
      '<ellipse cx="112" cy="76" rx="24" ry="13" fill="#fffdf8" stroke="#d5cfc6" stroke-width="1.5"/>' +
      '<ellipse cx="106" cy="75" rx="11" ry="6.5" fill="#9a4431"/>' +
      '<circle cx="122" cy="74" r="5" fill="#4f9d5a"/><circle cx="117" cy="80" r="4" fill="#63b56c"/>' +
      '<ellipse cx="168" cy="68" rx="16" ry="8" fill="#f2c94c" stroke="#c89b24" stroke-width="1.4"/>' +
      '<ellipse cx="168" cy="52" rx="18" ry="8" fill="#5aa66c"/>' +
      '<circle cx="162" cy="49" r="3.5" fill="#dc4c3e"/><circle cx="174" cy="51" r="3" fill="#dc4c3e"/>' +
      '</svg>',
    boy: '<svg viewBox="0 0 220 112" aria-label="草地幼童场景：穿橙衣小男孩在绿草地上玩球，背景树木，无第二人">' +
      '<rect width="220" height="62" fill="#d8ecfa"/><rect y="62" width="220" height="50" fill="#77b96b"/>' +
      '<circle cx="38" cy="48" r="20" fill="#528f52"/><circle cx="60" cy="52" r="16" fill="#467e46"/>' +
      '<circle cx="182" cy="46" r="22" fill="#528f52"/><circle cx="160" cy="53" r="14" fill="#467e46"/>' +
      '<circle cx="110" cy="45" r="9.5" fill="#f3c19d"/><path d="M101 42c2-7 16-7 18 0" fill="#543825"/>' +
      '<rect x="102" y="55" width="16" height="22" rx="5" fill="#d97757"/>' +
      '<path d="M102 60l-9 9M118 60l10 7M106 77l-3 14M114 77l4 14" stroke="#364a63" stroke-width="4" stroke-linecap="round"/>' +
      '<circle cx="136" cy="88" r="8" fill="#ffffff" stroke="#333" stroke-width="1.5"/>' +
      '<circle cx="136" cy="88" r="2.5" fill="#333"/>' +
      '</svg>',
    soccer: '<svg viewBox="0 0 220 112" aria-label="绿茵女足场景：绿衣球员踢球、黄色边旗与一名后方裁判">' +
      '<rect width="220" height="44" fill="#cfe5d4"/><rect y="44" width="220" height="68" fill="#57a461"/>' +
      '<line x1="16" y1="78" x2="204" y2="78" stroke="#ffffff" stroke-opacity=".75" stroke-width="1.8"/>' +
      '<line x1="176" y1="36" x2="176" y2="78" stroke="#e2e2e2" stroke-width="2.2"/>' +
      '<polygon points="176,36 196,42 176,49" fill="#f2c94c"/>' +
      '<circle cx="52" cy="44" r="6" fill="#f1c09b"/><rect x="47" y="51" width="10" height="15" rx="3" fill="#2d2f36"/>' +
      '<path d="M49 66v10M55 66v10" stroke="#2d2f36" stroke-width="3" stroke-linecap="round"/>' +
      '<circle cx="108" cy="40" r="8.5" fill="#f1c09b"/><path d="M100 38c2-6 14-6 16 0" fill="#4b3222"/>' +
      '<rect x="100" y="49" width="16" height="21" rx="4" fill="#189a58"/>' +
      '<path d="M104 70l-3 16M112 70l10 13" stroke="#1e242b" stroke-width="4" stroke-linecap="round"/>' +
      '<circle cx="132" cy="85" r="7" fill="#ffffff" stroke="#222" stroke-width="1.5"/>' +
      '<polygon points="130,83 134,83 133,87 131,87" fill="#222"/>' +
      '</svg>',
  };
})();
