// Genera la presentacion de sustentacion del proyecto de grado.
// Uso: NODE_PATH=<carpeta con pptxgenjs, react-icons, react, react-dom, sharp> node presentacion_sustentacion.js <skill_pptx_dir>
// Salida: Presentacion_Sustentacion/Sustentacion_periodicidad_LS_entropia.pptx
// Todas las cifras provienen de Tesis/main.tex (Capitulos 4 a 8). No usa datos de VVV.

const path = require("path");
const pptxgen = require("pptxgenjs");
const sharp = require("sharp");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const fa = require("react-icons/fa");

const ROOT = path.resolve(__dirname, "..");
const P = (...a) => path.join(ROOT, ...a);
const OUT = P("Presentacion_Sustentacion", "Sustentacion_periodicidad_LS_entropia.pptx");
const SKILL = process.argv[2];
const { applyTheme } = require(path.join(SKILL, "scripts", "apply_theme.js"));

// Paleta del deck de avances (colores institucionales Uniandes).
const HEX = {
  tinta: "141412", texto: "2E2E2A", gris: "6B6A64", grisClaro: "9A9893",
  tarjeta: "F6F6F2", verde: "7BA654", verdeOsc: "5E7E3E", agua: "4596A4",
  amarillo: "F5D04C", naranja: "EB6834", fondoOsc: "22341A", crema: "F4F3EC", bordeSuave: "C9D6BE",
};
const THEME = {
  name: "Sustentacion Uniandes",
  headFontFace: "Franklin Gothic Demi",
  bodyFontFace: "Franklin Gothic Book",
  colors: {
    dk1: HEX.tinta, lt1: "FFFFFF", dk2: HEX.texto, lt2: HEX.tarjeta,
    accent1: HEX.verde, accent2: HEX.agua, accent3: HEX.amarillo, accent4: HEX.naranja,
    accent5: HEX.verdeOsc, accent6: HEX.fondoOsc, hlink: HEX.agua, folHlink: HEX.verdeOsc,
  },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
pres.author = "Juan David Aparicio";
pres.title = "Determinación de periodicidad en estrellas variables";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
// Alias de esquema
const S = {
  tinta: C.text1, texto: C.text2, fondo: C.background1, tarjeta: C.background2,
  verde: C.accent1, agua: C.accent2, amarillo: C.accent3, naranja: C.accent4, verdeOsc: C.accent5, fondoOsc: C.accent6,
};

// ---------- iconos ----------
async function icono(Comp, hex, px = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: "#" + hex, size: px }));
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}
async function tam(f) { const m = await sharp(f).metadata(); return { w: m.width, h: m.height }; }
// Ajusta una imagen dentro de una caja, centrada.
async function imgFit(slide, file, x, y, w, h, alt, align = "center") {
  const s = await tam(file);
  const r = Math.min(w / s.w, h / s.h);
  const iw = s.w * r, ih = s.h * r;
  const ix = align === "left" ? x : x + (w - iw) / 2;
  slide.addImage({ path: file, x: ix, y: y + (h - ih) / 2, w: iw, h: ih, altText: alt });
  return { x: ix, y: y + (h - ih) / 2, w: iw, h: ih };
}

const TXT = { isTextBox: true, margin: 0, valign: "top" };

async function main() {
  const IC = {
    indice: await icono(fa.FaListOl, HEX.gris), estado: await icono(fa.FaBook, HEX.gris),
    motiv: await icono(fa.FaLightbulb, HEX.gris), datos: await icono(fa.FaDatabase, HEX.gris),
    metodo: await icono(fa.FaCogs, HEX.gris), result: await icono(fa.FaChartBar, HEX.gris),
    disc: await icono(fa.FaComments, HEX.gris), conclGris: await icono(fa.FaCheckCircle, HEX.gris),
    concl: await icono(fa.FaCheckCircle, HEX.bordeSuave), resp: await icono(fa.FaFolderOpen, HEX.gris),
  };
  const ICB = { // iconos blancos para circulos
    combinar: await icono(fa.FaLayerGroup, "FFFFFF"), refinar: await icono(fa.FaSearchPlus, "FFFFFF"),
    decidir: await icono(fa.FaCodeBranch, "FFFFFF"), validar: await icono(fa.FaCheckDouble, "FFFFFF"),
    forma: await icono(fa.FaShapes, "FFFFFF"), simetria: await icono(fa.FaBalanceScale, "FFFFFF"),
    puntos: await icono(fa.FaSlidersH, "FFFFFF"), vvv: await icono(fa.FaSatelliteDish, "FFFFFF"),
    estado: await icono(fa.FaBook, "FFFFFF"), motiv: await icono(fa.FaLightbulb, "FFFFFF"),
    datos: await icono(fa.FaDatabase, "FFFFFF"), metodo: await icono(fa.FaCogs, "FFFFFF"),
    result: await icono(fa.FaChartBar, "FFFFFF"), disc: await icono(fa.FaComments, "FFFFFF"),
    concl: await icono(fa.FaCheckCircle, "FFFFFF"), espectral: await icono(fa.FaWaveSquare, "FFFFFF"),
    fase: await icono(fa.FaThLarge, "FFFFFF"), ml: await icono(fa.FaProjectDiagram, "FFFFFF"),
    caract: await icono(fa.FaMicroscope, "FFFFFF"), sint: await icono(fa.FaFlask, "FFFFFF"),
    comparar: await icono(fa.FaBalanceScale, "FFFFFF"),
  };
  const ESQUINA = P("Presentacion_Sustentacion", "img", "esquina.png");

  // ---------- layouts ----------
  pres.defineSlideMaster({
    title: "PORTADA", background: { color: S.fondo },
    objects: [
      { image: { path: P("Presentacion_Sustentacion", "img", "portada_franjas.png"), x: 0, y: 1.95, w: 5.5, h: 5.55 } },
      { image: { path: P("Tesis", "img", "logouniversidad.png"), x: 0.67, y: 0.44, w: 2.64, h: 1.24 } },
      { placeholder: { options: { name: "title", type: "title", x: 4.6, y: 0.95, w: 7.85, h: 2.7, align: "right", valign: "top",
        fontFace: THEME.headFontFace, fontSize: 30, color: S.tinta, margin: 0, lineSpacingMultiple: 1.0 }, text: "" } },
    ],
  });
  // Secciones formales de la defensa: rotulo sobre el titulo y en el pie de pagina.
  const secciones = {
    indice: { nombre: "INDICE", ceja: "", rotulo: "Contenido", icon: IC.indice },
    estado: { nombre: "ESTADO", ceja: "1 · ESTADO DEL ARTE", rotulo: "1 · Estado del arte", icon: IC.estado },
    motiv: { nombre: "MOTIVACION", ceja: "2 · MOTIVACIÓN Y OBJETIVOS", rotulo: "2 · Motivación y objetivos", icon: IC.motiv },
    datos: { nombre: "DATOS", ceja: "3 · DATOS", rotulo: "3 · Datos", icon: IC.datos },
    metodo: { nombre: "METODO", ceja: "4 · METODOLOGÍA", rotulo: "4 · Metodología", icon: IC.metodo },
    result: { nombre: "RESULTADOS", ceja: "5 · RESULTADOS", rotulo: "5 · Resultados", icon: IC.result },
    disc: { nombre: "DISCUSION", ceja: "6 · DISCUSIÓN DE RESULTADOS", rotulo: "6 · Discusión", icon: IC.disc },
    concl: { nombre: "CONCLUSIONES", ceja: "7 · CONCLUSIONES", rotulo: "7 · Conclusiones", icon: IC.conclGris },
    resp: { nombre: "RESPALDO", ceja: "RESPALDO", rotulo: "Respaldo", icon: IC.resp },
  };
  for (const k of Object.keys(secciones)) {
    const s = secciones[k];
    pres.defineSlideMaster({
      title: s.nombre, background: { color: S.fondo },
      slideNumber: { x: 12.0, y: 6.9, w: 0.45, h: 0.26, fontSize: 12, color: S.texto, align: "right", fontFace: THEME.bodyFontFace },
      objects: [
        { image: { path: ESQUINA, x: 11.39, y: 0, w: 1.94, h: 1.94 } },
        { rect: { x: 0.89, y: 1.68, w: 1.67, h: 0.08, fill: { color: S.verde }, line: { type: "none" } } },
        { image: { data: s.icon, x: 0.89, y: 6.92, w: 0.2, h: 0.2 } },
        { text: { text: s.rotulo, options: { x: 1.19, y: 6.9, w: 2.6, h: 0.26, fontSize: 12, color: S.texto, margin: 0, valign: "middle", fontFace: THEME.bodyFontFace } } },
        ...(s.ceja ? [{ text: { text: s.ceja, options: { x: 0.89, y: 0.28, w: 8.0, h: 0.26, fontSize: 12, bold: true, color: S.verdeOsc, charSpacing: 1, margin: 0, valign: "middle", fontFace: THEME.bodyFontFace } } }] : []),
        { placeholder: { options: { name: "title", type: "title", x: 0.89, y: 0.6, w: 10.25, h: 0.98, align: "left", valign: "bottom",
          fontFace: THEME.headFontFace, fontSize: 28, color: S.tinta, margin: 0, lineSpacingMultiple: 0.95 }, text: "" } },
      ],
    });
  }
  pres.defineSlideMaster({
    title: "OSCURA", background: { color: S.fondoOsc },
    slideNumber: { x: 12.0, y: 6.9, w: 0.45, h: 0.26, fontSize: 12, color: S.lt2 || S.tarjeta, align: "right", fontFace: THEME.bodyFontFace },
    objects: [
      { image: { path: ESQUINA, x: 11.39, y: 0, w: 1.94, h: 1.94 } },
      { rect: { x: 0.89, y: 2.13, w: 1.67, h: 0.08, fill: { color: S.amarillo }, line: { type: "none" } } },
      { image: { data: IC.concl, x: 0.89, y: 6.92, w: 0.2, h: 0.2 } },
      { text: { text: "7 · Conclusiones", options: { x: 1.19, y: 6.9, w: 2.6, h: 0.26, fontSize: 12, color: S.tarjeta, margin: 0, valign: "middle", fontFace: THEME.bodyFontFace } } },
      { placeholder: { options: { name: "title", type: "title", x: 0.89, y: 1.05, w: 10.25, h: 0.98, align: "left", valign: "bottom",
        fontFace: THEME.headFontFace, fontSize: 28, color: S.fondo, margin: 0, lineSpacingMultiple: 0.95 }, text: "" } },
    ],
  });

  // ---------- ayudantes de composicion ----------
  const nueva = (master, seccion, titulo) => {
    const sl = pres.addSlide({ masterName: master, sectionTitle: seccion });
    sl.addText(titulo, { placeholder: "title" });
    return sl;
  };
  const fuente = (sl, txt, x = 3.75) => sl.addText(txt, { ...TXT, x, y: 6.9, w: 8.0, h: 0.26, fontSize: 11, color: S.texto, valign: "middle" });
  // Tarjeta con titulo y cuerpo
  const tarjeta = (sl, x, y, w, h, titulo, cuerpo, acento = S.verde, tamCuerpo = 15) => {
    sl.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: { color: S.tarjeta }, line: { type: "none" }, objectName: "tarjeta" });
    sl.addShape(pres.shapes.RECTANGLE, { x, y, w: 0.06, h, fill: { color: acento }, line: { type: "none" } });
    sl.addText(titulo, { ...TXT, x: x + 0.28, y: y + 0.18, w: w - 0.45, h: 0.36, fontSize: 16, bold: true, color: S.tinta });
    if (cuerpo) sl.addText(cuerpo, { ...TXT, x: x + 0.28, y: y + 0.58, w: w - 0.45, h: h - 0.7, fontSize: tamCuerpo, color: S.texto, lineSpacingMultiple: 1.05 });
  };
  // Cifra grande con rotulo
  const cifra = (sl, x, y, w, valor, rotulo, color = S.verdeOsc, tam = 40) => {
    sl.addText(valor, { ...TXT, x, y, w, h: 0.7, fontSize: tam, color, fontFace: THEME.headFontFace, valign: "bottom" });
    sl.addText(rotulo, { ...TXT, x, y: y + 0.75, w, h: 0.62, fontSize: 15, color: S.texto, lineSpacingMultiple: 1.0 });
  };
  const circuloIcono = (sl, x, y, d, data, color) => {
    sl.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color }, line: { type: "none" } });
    sl.addImage({ data, x: x + d * 0.25, y: y + d * 0.25, w: d * 0.5, h: d * 0.5 });
  };
  const ejes = { catAxisLabelColor: HEX.texto, valAxisLabelColor: HEX.texto, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
    dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", titleFontFace: "+mn-lt",
    valGridLine: { color: "E4E3DF", size: 0.75 }, catGridLine: { style: "none" }, catAxisLineShow: true, valAxisLineShow: false };

  // =====================================================================
  // Portada
  // =====================================================================
  pres.addSection({ title: "Portada" });
  let s = pres.addSlide({ masterName: "PORTADA", sectionTitle: "Portada" });
  s.addText("Determinación de periodicidad en estrellas variables mediante la combinación del periodograma de Lomb–Scargle y el método de mínima entropía", { placeholder: "title" });
  s.addShape(pres.shapes.RECTANGLE, { x: 10.36, y: 3.95, w: 2.08, h: 0.1, fill: { color: S.verde }, line: { type: "none" } });
  s.addText("Sustentación del proyecto de grado en Física", { ...TXT, x: 5.6, y: 4.3, w: 6.85, h: 0.42, fontSize: 20, bold: true, color: S.tinta, align: "right" });
  s.addText("Juan David Aparicio", { ...TXT, x: 5.6, y: 4.85, w: 6.85, h: 0.38, fontSize: 18, color: S.texto, align: "right" });
  s.addText("Director: Prof. Dr. Alejandro García", { ...TXT, x: 5.6, y: 5.3, w: 6.85, h: 0.38, fontSize: 18, color: S.texto, align: "right" });
  s.addText("Departamento de Física · Universidad de los Andes", { ...TXT, x: 5.6, y: 5.75, w: 6.85, h: 0.34, fontSize: 15, color: S.texto, align: "right" });
  s.addNotes("Presentarse en una frase. Anunciar la pregunta del trabajo: si combinar en paralelo Lomb–Scargle y un criterio de mínima entropía permite determinar periodos mejor que cada método por separado. Adelantar que la respuesta es un sí con matices, que depende del régimen de los datos. Unos 20 segundos.");

  // =====================================================================
  // Indice
  // =====================================================================
  pres.addSection({ title: "Contenido" });
  s = nueva("INDICE", "Contenido", "Contenido de la charla");
  const indice = [
    [ICB.estado, HEX.agua, "Estado del arte", "El periodo y los métodos usuales para determinarlo"],
    [ICB.motiv, HEX.amarillo, "Motivación y objetivos", "Por qué fallan en binarias y qué se propuso"],
    [ICB.datos, HEX.verde, "Datos", "OGLE, curvas sintéticas y TESS"],
    [ICB.metodo, HEX.verdeOsc, "Metodología", "Búsqueda combinada, refinamiento y decisión de rama"],
    [ICB.result, HEX.agua, "Resultados", "Cada método por separado y el método unificado"],
    [ICB.disc, HEX.naranja, "Discusión de resultados", "Cuándo conviene combinar ambos criterios"],
    [ICB.concl, HEX.verdeOsc, "Conclusiones", "Respuesta a la pregunta y trabajo futuro"],
  ];
  for (let i = 0; i < indice.length; i++) {
    const col = i < 4 ? 0 : 1, fila = i < 4 ? i : i - 4;
    const x = 0.89 + col * 5.95, y = 2.05 + fila * 1.15;
    circuloIcono(s, x, y, 0.72, indice[i][0], indice[i][1]);
    s.addText(`${i + 1} · ${indice[i][2]}`, { ...TXT, x: x + 0.95, y: y + 0.02, w: 4.8, h: 0.38, fontSize: 20, bold: true, color: S.tinta });
    s.addText(indice[i][3], { ...TXT, x: x + 0.95, y: y + 0.42, w: 4.8, h: 0.34, fontSize: 15, color: S.texto });
  }
  s.addNotes("Recorrido de la charla en siete partes: el estado del arte de la determinación de periodos, la motivación y los objetivos, los datos, la metodología, los resultados, su discusión y las conclusiones. Unos 30 segundos.");


  // =====================================================================
  // Estado del arte: el periodo
  // =====================================================================
  pres.addSection({ title: "Estado del arte" });
  s = nueva("ESTADO", "Estado del arte", "El periodo permite clasificar las estrellas variables y estimar sus distancias");
  const curvas = [
    ["OGLE-LMC-CEP-2491.png", "Cefeida clásica", "P = 1.0659 d", HEX.verde],
    ["OGLE-BLG-RRLYR-09643.png", "RR Lyrae", "P = 0.3898 d", HEX.agua],
    ["OGLE-LMC-ECL-08181.png", "Binaria eclipsante", "P = 58.574 d", HEX.amarillo],
  ];
  for (let i = 0; i < 3; i++) {
    const x = 0.89 + i * 3.92;
    s.addShape(pres.shapes.RECTANGLE, { x, y: 2.05, w: 3.62, h: 3.35, fill: { color: S.tarjeta }, line: { type: "none" } });
    await imgFit(s, P("Presentacion_Avances", "img", curvas[i][0]), x + 0.2, 2.2, 3.22, 2.1, `Curva de luz plegada en fase de una ${curvas[i][1]} de OGLE`);
    s.addText(curvas[i][1], { ...TXT, x: x + 0.2, y: 4.45, w: 3.22, h: 0.36, fontSize: 18, bold: true, color: S.tinta, align: "center" });
    s.addText(curvas[i][2], { ...TXT, x: x + 0.2, y: 4.85, w: 3.22, h: 0.32, fontSize: 15, color: S.texto, align: "center" });
  }
  s.addText("OGLE, VVV/VVVX y TESS reúnen curvas de luz de millones de estrellas: el periodo debe determinarse de forma automática y robusta.",
    { ...TXT, x: 0.89, y: 5.7, w: 11.56, h: 0.7, fontSize: 17, color: S.texto });
  fuente(s, "Soszyński (2024); curvas: OGLE Atlas");
  s.addNotes("Las tres morfologías del trabajo, todas de OGLE: Cefeidas clásicas, RR Lyrae y binarias eclipsantes. Del periodo dependen la clasificación de la variabilidad, el cálculo de masas, radios y luminosidades y, en las Cefeidas, la distancia por la relación periodo–luminosidad. Señalar ya la diferencia de forma: las pulsantes tienen un solo máximo por ciclo; la binaria, dos eclipses estrechos. Con el volumen de los cartografiados actuales, el periodo no puede determinarse a mano. Unos 40 segundos.");

  // =====================================================================
  // Estado del arte: metodos usuales
  // =====================================================================
  s = nueva("ESTADO", "Estado del arte", "Los métodos usuales son espectrales, de orden de fase o de aprendizaje automático");
  const familias = [
    [ICB.espectral, HEX.agua, "Espectrales", "Fourier · Lomb–Scargle", "Ajustan sinusoides: son eficientes y tienen una estadística establecida, pero reparten la potencia entre armónicos.", "Lomb (1976); Scargle (1982)"],
    [ICB.fase, HEX.verde, "De orden de fase", "PDM · AOV · mínima entropía · entropía condicional", "Miden el orden de la curva plegada con cada periodo de prueba, sin suponer su forma.", "Cincotta et al. (1995); Graham et al. (2013a)"],
    [ICB.ml, HEX.amarillo, "Aprendizaje automático", "Clasificadores supervisados", "Se usan sobre todo para clasificar la variabilidad; dependen de la muestra de entrenamiento y son poco interpretables.", "Pérez-Ortiz et al. (2017); Elizabethson et al. (2023)"],
  ];
  for (let i = 0; i < 3; i++) {
    const x = 0.89 + i * 3.92;
    s.addShape(pres.shapes.RECTANGLE, { x, y: 2.0, w: 3.62, h: 3.3, fill: { color: S.tarjeta }, line: { type: "none" } });
    circuloIcono(s, x + 0.28, 2.2, 0.62, familias[i][0], familias[i][1]);
    s.addText(familias[i][2], { ...TXT, x: x + 1.05, y: 2.2, w: 2.45, h: 0.62, fontSize: 18, bold: true, color: S.tinta, valign: "middle" });
    s.addText(familias[i][3], { ...TXT, x: x + 0.28, y: 3.0, w: 3.15, h: 0.5, fontSize: 14, bold: true, color: S.verdeOsc });
    s.addText(familias[i][4], { ...TXT, x: x + 0.28, y: 3.55, w: 3.15, h: 1.25, fontSize: 15, color: S.texto, lineSpacingMultiple: 1.05 });
    s.addText(familias[i][5], { ...TXT, x: x + 0.28, y: 4.88, w: 3.25, h: 0.3, fontSize: 11, color: S.texto });
  }
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.89, y: 5.5, w: 11.56, h: 1.1, fill: { color: S.fondoOsc }, line: { type: "none" }, rectRadius: 0.08 });
  s.addText("GRAHAM ET AL. (2013b) · CRTS, MACHO Y ASAS", { ...TXT, x: 1.19, y: 5.64, w: 11.0, h: 0.28, fontSize: 12, bold: true, color: S.amarillo, charSpacing: 1 });
  s.addText("Los métodos de orden de fase y la entropía condicional dan los mejores resultados, pero «el aliasing de periodos y la identificación de armónicos siguen siendo problemas significativos».",
    { ...TXT, x: 1.19, y: 5.95, w: 11.0, h: 0.6, fontSize: 16, color: S.fondo });
  s.addNotes("Tres familias. Los métodos espectrales, con el periodograma de Lomb–Scargle como estándar para datos con muestreo irregular, ajustan sinusoides: son rápidos y tienen estadística conocida, pero ante señales con armónicos fuertes reparten la potencia. Los métodos de orden de fase, como PDM, AOV, la mínima entropía de Cincotta et al. (1995) y la entropía condicional de Graham et al. (2013a), pliegan la curva y miden cuán ordenada queda, sin suponer forma. El aprendizaje automático, con trabajos de la Universidad de los Andes como Pérez-Ortiz et al. (2017) y Elizabethson et al. (2023), se usa sobre todo para clasificar, no para determinar el periodo. La comparación de referencia de Graham et al. (2013b) concluye que, incluso con los mejores métodos, el aliasing y los armónicos siguen siendo un problema abierto. Unos 75 segundos.");


  // =====================================================================
  // Estado del arte: los dos metodos
  // =====================================================================
  s = nueva("ESTADO", "Estado del arte", "Lomb–Scargle ajusta una sinusoide; la mínima entropía mide el orden del plegado");
  const met = [
    ["pres_esquema_ls.png", "Periodograma de Lomb–Scargle", "Puntúa cada frecuencia por la varianza que explica una sinusoide.", HEX.agua],
    ["pres_esquema_entropia.png", "Método de mínima entropía", "Cuenta la ocupación de una grilla de fase y magnitud; no supone forma.", HEX.verde],
  ];
  for (let i = 0; i < 2; i++) {
    const x = 0.89 + i * 5.89;
    s.addText(met[i][1], { ...TXT, x, y: 2.0, w: 5.67, h: 0.38, fontSize: 18, bold: true, color: S.tinta });
    await imgFit(s, P("Presentacion_Avances", "img", met[i][0]), x, 2.5, 5.67, 3.2, i === 0
      ? "Esquema: curva plegada en fase con un ajuste sinusoidal superpuesto"
      : "Esquema: curva plegada sobre una grilla de 7 por 7 en fase y magnitud con las celdas ocupadas sombreadas", "left");
    s.addText(met[i][2], { ...TXT, x, y: 5.85, w: 5.4, h: 0.6, fontSize: 16, color: S.texto });
  }
  fuente(s, "Lomb (1976); Scargle (1982); Cincotta et al. (1995)");
  s.addNotes("Lomb–Scargle ajusta, para cada frecuencia de prueba, una sinusoide por mínimos cuadrados; la potencia es la fracción de varianza explicada. La mínima entropía pliega la curva con cada periodo de prueba, divide el cuadrado de fase y magnitud en L por K celdas y calcula la entropía de Shannon de la ocupación: el periodo correcto concentra los puntos en pocas celdas. Son los dos métodos que combina este trabajo. La expectativa inicial era que, al no suponer forma, la entropía funcionara mejor en curvas no sinusoidales como los eclipses. Unos 50 segundos.");

  // =====================================================================
  // Motivacion: binarias
  // =====================================================================
  pres.addSection({ title: "Motivación y objetivos" });
  s = nueva("MOTIVACION", "Motivación y objetivos", "En las binarias eclipsantes, ambas familias tienden a recuperar la mitad del periodo");
  s.addText([{ text: "Plegada con P", options: { color: S.verdeOsc, bold: true } }, { text: " (catálogo)" }], { ...TXT, x: 0.89, y: 2.05, w: 3.3, h: 0.34, fontSize: 16, color: S.texto });
  s.addText([{ text: "Plegada con P/2", options: { color: S.naranja, bold: true } }, { text: " (Lomb–Scargle)" }], { ...TXT, x: 4.15, y: 2.05, w: 3.5, h: 0.34, fontSize: 16, color: S.texto });
  await imgFit(s, P("Presentacion_Sustentacion", "img", "binaria_p_vs_pmedios.png"), 0.89, 2.45, 6.6, 2.45,
    "Binaria eclipsante OGLE-LMC-ECL-01807 plegada con su periodo de catálogo, con dos eclipses de distinta profundidad, y con la mitad del periodo, con ambos eclipses superpuestos", "left");
  s.addText("Con P/2, el eclipse primario y el secundario caen en la misma fase: el plegado parece ordenado, pero el periodo es la mitad.",
    { ...TXT, x: 0.89, y: 5.2, w: 6.6, h: 0.9, fontSize: 17, color: S.tinta });
  cifra(s, 7.95, 2.0, 4.5, "82%", "de 617 binarias y elipsoidales de Hipparcos: Lomb–Scargle da P/2 (Dubath et al. 2011)", S.naranja, 36);
  cifra(s, 7.95, 3.5, 4.5, "12%", "de las curvas de MACHO, sobre todo binarias: la entropía condicional da P/2 (Graham et al. 2013a)", S.naranja, 36);
  tarjeta(s, 7.95, 5.15, 4.5, 1.3, "Mínima entropía y cadencia diaria", "Mínimos espurios en fracciones de un día, sin corrección sencilla (Henao 2021).", S.amarillo, 14);
  fuente(s, "Ejemplo: OGLE-LMC-ECL-01807, banda I de OGLE");
  s.addNotes("La dificultad central está en las binarias eclipsantes. Dos eclipses por órbita hacen que la curva se parezca a una señal del doble de frecuencia, y al plegar con la mitad del periodo ambos eclipses se superponen y el plegado parece ordenado. Está documentado: en Hipparcos, Dubath et al. (2011) encontraron que Lomb–Scargle da la mitad del periodo en el 82% de 617 binarias y elipsoidales, y optaron por duplicar siempre el periodo. La entropía condicional tampoco está exenta: Graham et al. (2013a) reportan la mitad del periodo en el 12% de las curvas de MACHO, sobre todo binarias. La mínima entropía de Shannon, además, sufre con la cadencia diaria de los cartografiados terrestres, como mostró Henao (2021). Unos 60 segundos.");


  // =====================================================================
  // Motivacion: pregunta y objetivos
  // =====================================================================
  s = nueva("MOTIVACION", "Motivación y objetivos", "Como los errores no se comparten, la pregunta es si combinar ambos criterios los corrige");
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.89, y: 1.95, w: 11.56, h: 1.2, fill: { color: S.fondoOsc }, line: { type: "none" }, rectRadius: 0.08 });
  s.addText("PREGUNTA CIENTÍFICA", { ...TXT, x: 1.19, y: 2.08, w: 11.0, h: 0.28, fontSize: 12, bold: true, color: S.amarillo, charSpacing: 1 });
  s.addText("¿Puede una combinación en paralelo de Lomb–Scargle y de la mínima entropía determinar periodos con más aciertos que cada método por separado?",
    { ...TXT, x: 1.19, y: 2.4, w: 11.0, h: 0.7, fontSize: 18, color: S.fondo });
  s.addText("OBJETIVO GENERAL", { ...TXT, x: 0.89, y: 3.35, w: 8, h: 0.28, fontSize: 12, bold: true, color: S.verdeOsc, charSpacing: 1 });
  s.addText("Desarrollar y validar un método para determinar periodos de forma robusta que integre el periodograma de Lomb–Scargle y el criterio de mínima entropía, en curvas de luz con distintas morfologías.",
    { ...TXT, x: 0.89, y: 3.65, w: 11.56, h: 0.65, fontSize: 16, color: S.tinta });
  s.addText("OBJETIVOS ESPECÍFICOS", { ...TXT, x: 0.89, y: 4.45, w: 8, h: 0.28, fontSize: 12, bold: true, color: S.verdeOsc, charSpacing: 1 });
  const objs = [
    [ICB.caract, HEX.agua, "Caracterizar", "Cada método por separado, en cada tipo de variabilidad."],
    [ICB.combinar, HEX.verde, "Integrar", "Diseñar un esquema que combine ambos criterios."],
    [ICB.sint, HEX.amarillo, "Evaluar", "Curvas sintéticas con distinto ruido y número de puntos."],
    [ICB.comparar, HEX.verdeOsc, "Comparar", "Frente a cada método por separado, en datos reales."],
  ];
  for (let i = 0; i < 4; i++) {
    const x = 0.89 + i * 2.96;
    circuloIcono(s, x, 4.85, 0.6, objs[i][0], objs[i][1]);
    s.addText(`${i + 1}. ${objs[i][2]}`, { ...TXT, x: x + 0.75, y: 4.85, w: 2.0, h: 0.6, fontSize: 17, bold: true, color: S.tinta, valign: "middle" });
    s.addText(objs[i][3], { ...TXT, x, y: 5.6, w: 2.7, h: 0.9, fontSize: 15, color: S.texto });
  }
  s.addNotes("Lomb–Scargle falla por la forma de la curva y la entropía por la cadencia: sus errores son distintos, de modo que una frecuencia respaldada por ambos debería ser más confiable. Esa es la hipótesis, y de ahí la pregunta. El objetivo general es desarrollar y validar un método que integre ambos criterios. Los específicos: caracterizar cada método por separado, diseñar el esquema de integración, evaluarlo con curvas sintéticas y compararlo con cada método por separado en datos reales. El trabajo se concentró en el periodo, no en la fase, y la aplicación a VVV/VVVX planteada en el cuarto objetivo quedó como trabajo futuro; los datos reales fueron OGLE y TESS. Unos 60 segundos.");


  // =====================================================================
  // Datos
  // =====================================================================
  pres.addSection({ title: "Datos" });
  s = nueva("DATOS", "Datos", "El método se evaluó en tres regímenes de muestreo con periodos de referencia");
  const datos = [
    ["6000", "curvas de OGLE", "3000 binarias, 1500 Cefeidas y 1500 RR Lyrae. Banda I, una observación por noche, mediana de 579 puntos.", HEX.verde, "Diseño del método"],
    ["6480", "curvas sintéticas", "720 plantillas de OGLE con 3 niveles de ruido y 25%, 50% o 100% de los puntos.", HEX.amarillo, "Ruido y número de puntos"],
    ["720", "estrellas de TESS", "360 binarias, 180 Cefeidas y 180 RR Lyrae. Un sector de unos 27 d, en intervalos de 30 min.", HEX.agua, "Otra cadencia e instrumento"],
  ];
  for (let i = 0; i < 3; i++) {
    const x = 0.89 + i * 3.92;
    s.addShape(pres.shapes.RECTANGLE, { x, y: 2.05, w: 3.62, h: 3.6, fill: { color: S.tarjeta }, line: { type: "none" } });
    s.addShape(pres.shapes.RECTANGLE, { x, y: 2.05, w: 0.06, h: 3.6, fill: { color: datos[i][3] }, line: { type: "none" } });
    s.addText(datos[i][4].toUpperCase(), { ...TXT, x: x + 0.3, y: 2.3, w: 3.1, h: 0.3, fontSize: 12, bold: true, color: S.verdeOsc, charSpacing: 1 });
    s.addText(datos[i][0], { ...TXT, x: x + 0.3, y: 2.65, w: 3.1, h: 0.8, fontSize: 44, color: S.tinta, fontFace: THEME.headFontFace, valign: "bottom" });
    s.addText(datos[i][1], { ...TXT, x: x + 0.3, y: 3.5, w: 3.1, h: 0.36, fontSize: 18, bold: true, color: S.tinta });
    s.addText(datos[i][2], { ...TXT, x: x + 0.3, y: 4.0, w: 3.1, h: 2.1, fontSize: 15, color: S.texto, lineSpacingMultiple: 1.05 });
  }
  fuente(s, "Pawlak et al. (2016) y subcatálogos del OCVS; Prša et al. (2022); VSX: Watson et al. (2006)");
  s.addNotes("Tres pruebas, de menor a mayor independencia. OGLE, con el que se tomaron todas las decisiones de diseño: 3000 binarias de la Nube Mayor y 1500 Cefeidas y 1500 RR Lyrae, con una observación por noche durante varios años. Curvas sintéticas con periodo conocido por construcción: plantillas de 720 estrellas de OGLE con tres niveles de ruido y tres fracciones de puntos. TESS: otro instrumento, otra banda y una cadencia casi continua de un solo sector, con binarias de Prša et al. (2022) y pulsantes de VSX. Criterio de acierto en todos los casos: error relativo menor al 1% respecto del periodo de referencia, que solo se usa para evaluar. Unos 60 segundos.");

  // =====================================================================
  // Metodologia: esquema
  // =====================================================================
  pres.addSection({ title: "Metodología" });
  s = nueva("METODO", "Metodología", "El método unificado busca P₀ con ambos criterios y solo refina si la curva parece eclipsante");
  const caja = (x, y, w, h, txt, fill, color, borde) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.06, fill: { color: fill }, line: borde ? { color: borde, width: 1 } : { type: "none" } });
    s.addText(txt, { isTextBox: true, x, y, w, h, margin: 4, fontSize: 15, color, align: "center", valign: "middle" });
  };
  const flecha = (x1, y1, x2, y2) => s.addShape(pres.shapes.LINE, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1) || 0, h: Math.abs(y2 - y1) || 0,
    flipV: y2 < y1, line: { color: HEX.verdeOsc, width: 2, endArrowType: "triangle" } });
  s.addText("ETAPA 1 · BÚSQUEDA GLOBAL SOBRE 10⁵ FRECUENCIAS", { ...TXT, x: 0.89, y: 2.0, w: 8, h: 0.3, fontSize: 13, bold: true, color: S.verdeOsc, charSpacing: 1 });
  caja(0.89, 2.85, 1.75, 0.7, "Curva de luz", S.tarjeta, S.tinta, HEX.bordeSuave);
  caja(3.2, 2.45, 2.6, 0.6, "Lomb–Scargle generalizado", "E3F0F2", S.tinta, HEX.agua);
  caja(3.2, 3.35, 2.6, 0.6, "Entropía condicional", "FCEDE6", S.tinta, HEX.naranja);
  caja(6.35, 2.85, 2.0, 0.7, "Producto de rangos", "EAF2E2", S.tinta, HEX.verde);
  caja(8.9, 2.85, 1.3, 0.7, "P₀", S.tinta, S.fondo);
  flecha(2.64, 3.2, 3.2, 2.75); flecha(2.64, 3.2, 3.2, 3.65); flecha(5.8, 2.75, 6.35, 3.2); flecha(5.8, 3.65, 6.35, 3.2); flecha(8.35, 3.2, 8.9, 3.2);
  s.addText("DECISIÓN DE RAMA Y ETAPA 2 · REFINAMIENTO POR SUBARMÓNICOS", { ...TXT, x: 0.89, y: 4.25, w: 9, h: 0.3, fontSize: 13, bold: true, color: S.verdeOsc, charSpacing: 1 });
  caja(0.89, 4.85, 3.0, 0.9, "¿Asimetría corregida > 0.5?", S.amarillo, S.tinta);
  caja(4.6, 4.75, 3.5, 0.55, "Sí · candidatos nP₀, n = 2,…,6, BIC", "EAF2E2", S.tinta, HEX.verde);
  caja(4.6, 5.45, 3.5, 0.55, "No · se conserva P₀", S.tarjeta, S.tinta, HEX.bordeSuave);
  caja(8.9, 4.95, 1.9, 0.85, "Periodo final", S.verdeOsc, S.fondo);
  flecha(3.89, 5.3, 4.6, 5.02); flecha(3.89, 5.3, 4.6, 5.72); flecha(8.1, 5.02, 8.9, 5.37); flecha(8.1, 5.72, 8.9, 5.37);
  s.addShape(pres.shapes.RECTANGLE, { x: 10.75, y: 2.45, w: 1.7, h: 1.6, fill: { color: S.tarjeta }, line: { type: "none" } });
  s.addText([{ text: "3 parámetros fijos", options: { bold: true, breakLine: true } }, { text: "H₀ = 4", options: { breakLine: true } }, { text: "L × K = 10 × 7", options: { breakLine: true } }, { text: "γ★ = 0.5" }],
    { ...TXT, x: 10.9, y: 2.6, w: 1.5, h: 1.35, fontSize: 14, color: S.tinta });
  s.addText("Ningún paso usa el periodo catalogado ni el tipo de variabilidad.", { ...TXT, x: 0.89, y: 6.2, w: 11.5, h: 0.34, fontSize: 16, color: S.texto });
  fuente(s, "Lomb–Scargle generalizado: Zechmeister & Kürster (2009) · implementado en la librería unipf");
  s.addNotes("Vista general antes del detalle. Etapa 1: Lomb–Scargle generalizado y entropía condicional se calculan en paralelo sobre la misma grilla uniforme de 10 a la 5 frecuencias, entre 0.1 y 100 d, y se combinan en un producto de rangos que entrega P0. Luego una decisión de rama: si la asimetría de las magnitudes, corregida por ruido, supera 0.5, la curva se trata como binaria y pasa a la etapa 2, que elige el múltiplo de P0 con el criterio de información bayesiano; si no, P0 es el periodo final. Tres parámetros, fijados de antemano. Todo está implementado en la librería unipf. Unos 45 segundos.");

  // =====================================================================
  // Metodologia: etapa 1
  // =====================================================================
  s = nueva("METODO", "Metodología", "En la etapa 1, una frecuencia solo gana si ambos criterios la respaldan");
  await imgFit(s, P("Presentacion_Avances", "img", "pres_combinacion.png"), 0.89, 1.95, 7.6, 4.75,
    "Periodogramas de Lomb–Scargle, entropía condicional y producto de rangos de una binaria de OGLE, con las curvas plegadas: Lomb–Scargle da un plegado sin estructura y el producto de rangos recupera los eclipses", "left");
  const ecu = (y, eq, txt) => {
    s.addShape(pres.shapes.RECTANGLE, { x: 8.85, y, w: 3.6, h: 0.6, fill: { color: S.tarjeta }, line: { type: "none" } });
    s.addText(eq, { isTextBox: true, x: 8.85, y, w: 3.6, h: 0.6, margin: 6, fontSize: 18, color: S.tinta, valign: "middle", align: "center", fontFace: "Cambria Math" });
    s.addText(txt, { ...TXT, x: 8.85, y: y + 0.72, w: 3.6, h: 0.85, fontSize: 15, color: S.texto });
  };
  ecu(2.1, "H(m|φ) = H(φ, m) − H(φ)", "Entropía condicional: descuenta la cobertura desigual en fase.");
  ecu(3.95, [{ text: "R(f) = q" }, { text: "LS", options: { subscript: true } }, { text: "(f) · q" }, { text: "H", options: { subscript: true } }, { text: "(f)" }], "Producto de percentiles: sin pesos libres; R alto exige ser bueno en ambos.");
  fuente(s, "Graham et al. (2013a); adaptado de Breitling et al. (2004)");
  s.addNotes("Dos ingredientes. Primero, en lugar de la entropía de Shannon se usa la entropía condicional de Graham et al. (2013a): a la entropía conjunta se le resta la de la cobertura en fase, de modo que los plegados que dejan columnas vacías por la cadencia dejan de parecer ordenados. Esta sustitución es indispensable: con Shannon la combinación no mejora a Lomb–Scargle. Segundo, como las escalas no son comparables, cada criterio se convierte en percentil y se multiplican. En el ejemplo, el máximo de Lomb–Scargle cae en un pico espurio; el producto elige el doble de la frecuencia orbital y, al duplicar, aparecen los eclipses. Unos 60 segundos.");

  // =====================================================================
  // Metodologia: etapa 2
  // =====================================================================
  s = nueva("METODO", "Metodología", "En la etapa 2, el BIC de series de Fourier decide cuántas veces multiplicar P₀");
  await imgFit(s, P("Tesis", "img", "hibrido_ejemplo_bic.png"), 0.89, 1.95, 6.9, 4.75,
    "Diferencia de BIC respecto de n igual a 2 para OGLE-LMC-ECL-14782, con el mínimo en n igual a 6, y curvas plegadas en 2P0 y en 6P0", "left");
  tarjeta(s, 8.2, 2.05, 4.25, 1.3, "Por defecto, n = 2", "Se suponen dos eclipses por órbita.", S.verde);
  tarjeta(s, 8.2, 3.55, 4.25, 1.3, "n = 3,…,6 solo si mejora el BIC", "Cada modelo usa nH₀ armónicos (H₀ = 4).", S.agua);
  s.addText("En el ejemplo, el BIC elige n = 6 y recupera el periodo catalogado, 9.202 d.", { ...TXT, x: 8.2, y: 5.15, w: 4.25, h: 0.9, fontSize: 16, color: S.tinta });
  fuente(s, "Schwarz (1978); duplicar el periodo de Lomb–Scargle en binarias: Dubath et al. (2011)");
  s.addNotes("Tras la etapa 1, ambos criterios comparten la degeneración armónica: en el 72.2% de las binarias el periodo correcto es el doble de P0. A cada candidato nP0 se le ajusta una serie de Fourier con n por H0 armónicos, de modo que todos los modelos tienen la misma resolución y el de P0 queda contenido en los demás, y se comparan con el BIC. La selección libre del mínimo falló, porque pasar de n igual a 1 a n igual a 2 cuesta unos 51 en BIC y dos eclipses parecidos no lo compensan. Por eso la regla tiene dos niveles: n igual a 2 por defecto, como Dubath et al. (2011) en Hipparcos, y un múltiplo mayor solo si el BIC lo prefiere. En el ejemplo, OGLE-LMC-ECL-14782, elige n igual a 6. Unos 55 segundos.");

  // =====================================================================
  // Metodologia: decision de rama
  // =====================================================================
  s = nueva("METODO", "Metodología", "La asimetría de las magnitudes separa binarias de pulsantes sin conocer el periodo");
  await imgFit(s, P("Presentacion_Sustentacion", "img", "sust_skew_ogle.png"), 0.89, 1.95, 7.4, 4.75,
    "Distribución acumulada del coeficiente de asimetría corregido para 3000 binarias, 1500 Cefeidas y 1500 RR Lyrae de OGLE, con el umbral en 0.5", "left");
  s.addShape(pres.shapes.RECTANGLE, { x: 8.65, y: 2.05, w: 3.8, h: 0.8, fill: { color: S.tarjeta }, line: { type: "none" } });
  s.addText([{ text: "γ̂" }, { text: "int", options: { subscript: true } }, { text: " = γ̂ · [μ̂₂ / (μ̂₂ − σ̄²)]" }, { text: "3/2", options: { superscript: true } }], { isTextBox: true, x: 8.65, y: 2.05, w: 3.8, h: 0.8, margin: 6, fontSize: 17, color: S.tinta, align: "center", valign: "middle", fontFace: "Cambria Math" });
  s.addText("Corrige la dilución que el ruido produce en la asimetría.", { ...TXT, x: 8.65, y: 2.95, w: 3.8, h: 0.6, fontSize: 15, color: S.texto });
  cifra(s, 8.65, 3.6, 1.85, "94.1%", "de las binarias supera el umbral", S.verdeOsc, 34);
  cifra(s, 10.6, 3.6, 1.85, "< 3%", "de las pulsantes lo supera", S.naranja, 34);
  s.addText("Los eclipses son excursiones breves hacia magnitudes débiles: γ̂ > 0.", { ...TXT, x: 8.65, y: 5.3, w: 3.8, h: 0.9, fontSize: 15, color: S.tinta });
  fuente(s, "6000 curvas de OGLE; umbral γ★ = 0.5 fijado con la muestra original");
  s.addNotes("Para aplicar el método sin conocer el tipo de estrella hace falta decidir cuándo refinar: aplicar la etapa 2 a ciegas lleva las pulsantes de casi 97% a casi 0%. Argumento físico: una binaria separada pasa la mayor parte de la órbita cerca del máximo de brillo y los eclipses son excursiones breves hacia magnitudes débiles, así que la distribución de magnitudes tiene cola hacia lo débil; en una Cefeida o una RR Lyrae ab ocurre lo contrario. No requiere el periodo. El ruido diluye la asimetría por el factor de la ecuación, que se invierte con los errores fotométricos. Con el umbral 0.5, superan el umbral el 94.1% de las binarias, el 0.8% de las Cefeidas y el 3.0% de las RR Lyrae; el área bajo la curva ROC es 0.973. Limitación anticipada: una curva casi sinusoidal tiene asimetría cercana a cero. Unos 55 segundos.");

  // =====================================================================
  // Resultados: Lomb-Scargle
  // =====================================================================
  pres.addSection({ title: "Resultados" });
  s = nueva("RESULTADOS", "Resultados", "Lomb–Scargle recupera casi siempre la mitad del periodo de las binarias eclipsantes");
  await imgFit(s, P("Tesis", "img", "ls_periodograma_binaria_alias.png"), 0.89, 1.95, 5.9, 4.75,
    "Periodograma de Lomb–Scargle de OGLE-LMC-ECL-01807 con el pico máximo al doble de la frecuencia catalogada, y curvas plegadas con el periodo real y con el encontrado", "left");
  cifra(s, 7.25, 2.0, 2.4, "98.4%", "Cefeidas clásicas", S.agua);
  cifra(s, 9.85, 2.0, 2.4, "97.5%", "RR Lyrae", S.agua);
  cifra(s, 7.25, 3.55, 2.4, "2.9%", "binarias eclipsantes", S.naranja);
  cifra(s, 9.85, 3.55, 2.4, "73.9%", "binarias, al aceptar P/2 y otros alias", S.grisClaro || S.texto);
  s.addText("Dos eclipses por órbita se parecen a una sinusoide del doble de frecuencia: el error es sistemático.",
    { ...TXT, x: 7.25, y: 5.3, w: 5.2, h: 0.9, fontSize: 17, color: S.tinta });
  fuente(s, "Objetivo 1, caracterización individual · 1500 estrellas de OGLE por tipo");
  s.addNotes("Primer objetivo: caracterizar cada método por separado, con 1500 estrellas de OGLE por tipo y criterio de acierto de error relativo menor al 1%. Lomb–Scargle es casi perfecto en pulsantes. En binarias acierta solo el 2.9%, con una mediana de error relativo de exactamente 0.5: recupera la mitad del periodo. En el ejemplo, OGLE-LMC-ECL-01807, al plegar con la mitad los dos eclipses se superponen. Al aceptar alias sube a 73.9%, lo que confirma que el problema es el armónico y no un fallo aleatorio. Unos 50 segundos.");

  // =====================================================================
  // Resultados: entropia
  // =====================================================================
  s = nueva("RESULTADOS", "Resultados", "La mínima entropía cae en mínimos falsos que produce la cadencia diaria");
  await imgFit(s, P("Tesis", "img", "entropia_periodograma_cefeida_falla.png"), 0.89, 1.95, 5.9, 4.75,
    "Periodograma de entropía de la Cefeida OGLE-GD-CEP-1856 con el mínimo global en 222 d y curvas plegadas con el periodo real y con el espurio", "left");
  cifra(s, 7.25, 2.0, 5.2, "2985 de 3000", "binarias con el mínimo global en una fracción simple de un día", S.naranja);
  s.addText([
    { text: "Inferior a Lomb–Scargle en los tres tipos: ", options: { bold: true, color: S.tinta } },
    { text: "22.3% en Cefeidas, 61.5% en RR Lyrae y 15.2% en binarias." },
  ], { ...TXT, x: 7.25, y: 3.8, w: 5.2, h: 0.9, fontSize: 17, color: S.texto });
  s.addText("Enmascarar esas fracciones elimina cerca del 61% de la grilla de frecuencias.",
    { ...TXT, x: 7.25, y: 4.9, w: 5.2, h: 0.8, fontSize: 17, color: S.texto });
  fuente(s, "Objetivo 1, caracterización individual · mismas 4500 estrellas de OGLE");
  s.addNotes("Contra la expectativa, la entropía fue peor que Lomb–Scargle en los tres tipos. La causa principal no es la forma de la curva sino la cadencia: con una observación por noche, al plegar en frecuencias cercanas a 1 ciclo por día los puntos se agrupan en una franja estrecha de fase y la entropía baja sin que haya señal. Henao (2021), trabajo de grado dirigido también por el profesor García, no halló corrección sencilla para la entropía. En binarias, estos mínimos capturan el mínimo global en 2985 de 3000 casos, y enmascararlos elimina cerca del 61% de la grilla. En el ejemplo, una Cefeida de 0.81 d tiene su mínimo de entropía en 222 d. Unos 50 segundos.");

  // =====================================================================
  // Resultados: binarias OGLE
  // =====================================================================
  s = nueva("RESULTADOS", "Resultados", "En 3000 binarias de OGLE, el método híbrido supera a Lomb–Scargle con la misma regla");
  s.addChart(pres.charts.BAR, [{ name: "Aciertos (%)", labels: ["Lomb–Scargle, siempre 2P", "Lomb–Scargle + regla híbrida", "Método híbrido", "Techo (usa el catálogo)"], values: [68.1, 72.4, 76.4, 89.3] }], {
    x: 0.89, y: 2.0, w: 7.2, h: 4.6, barDir: "col", barGapWidthPct: 55,
    chartColors: [HEX.agua, HEX.agua, HEX.verdeOsc, "D3D2CC"],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0\"%\"", dataLabelFontSize: 16, dataLabelColor: HEX.tinta,
    valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 20, valAxisLabelFontSize: 13, catAxisLabelFontSize: 14,
    showValAxisTitle: true, valAxisTitle: "Aciertos (%)", valAxisTitleFontSize: 14, valAxisTitleColor: HEX.texto,
    showLegend: false, ...ejes,
  });
  cifra(s, 8.6, 2.0, 3.85, "+8.2 puntos", "sobre duplicar siempre el periodo de Lomb–Scargle", S.verdeOsc, 36);
  cifra(s, 8.6, 3.55, 3.85, "p = 8.7 × 10⁻¹⁸", "McNemar frente a Lomb–Scargle con la misma regla: 158 contra 40 estrellas", S.verdeOsc, 30);
  s.addText("La ganancia se reparte entre la búsqueda combinada y el BIC, y se concentra entre 3 y 100 d.",
    { ...TXT, x: 8.6, y: 5.2, w: 3.85, h: 1.0, fontSize: 16, color: S.tinta });
  fuente(s, "McNemar (1947) · intervalo de Wilson (1927) del método híbrido: 74.8%–77.9%");
  s.addNotes("Resultado central. El método híbrido recupera el periodo de 2291 de 3000 binarias, 76.4%, sin usar el catálogo. La referencia natural, duplicar siempre el periodo de Lomb–Scargle, da 68.1%, y Lomb–Scargle con la misma regla híbrida, 72.4%. La comparación pareada de McNemar solo mira las estrellas discordantes: 158 que acierta solo el híbrido frente a 40 que acierta solo Lomb–Scargle, p de 8.7 por 10 a la menos 18. La ganancia de 8.2 puntos se reparte casi por igual entre la búsqueda combinada, 4.1, y el refinamiento por BIC, 4.2. Se concentra entre 3 y 100 d, donde el máximo de Lomb–Scargle cae con más frecuencia en picos sin relación con la órbita. El resultado se sostiene en las 2000 binarias agregadas después del diseño, con 76.9%. El techo, que usa el catálogo para elegir el múltiplo, es 89.3%. Unos 75 segundos.");

  // =====================================================================
  // Resultados: unificado OGLE
  // =====================================================================
  s = nueva("RESULTADOS", "Resultados", "Sin conocer el tipo, el método unificado conserva el acierto de Lomb–Scargle en pulsantes");
  s.addChart(pres.charts.BAR, [
    { name: "Decisión perfecta (tipo catalogado)", labels: ["Binarias", "Cefeidas", "RR Lyrae"], values: [76.4, 96.9, 97.5] },
    { name: "Método unificado (asimetría corregida)", labels: ["Binarias", "Cefeidas", "RR Lyrae"], values: [72.2, 96.3, 94.8] },
  ], {
    x: 0.89, y: 2.0, w: 7.2, h: 4.6, barDir: "col", barGapWidthPct: 60,
    chartColors: ["D3D2CC", HEX.verdeOsc], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", dataLabelFontSize: 14, dataLabelColor: HEX.tinta,
    valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 20, valAxisLabelFontSize: 13, catAxisLabelFontSize: 15,
    showValAxisTitle: true, valAxisTitle: "Aciertos (%)", valAxisTitleFontSize: 14, valAxisTitleColor: HEX.texto,
    showLegend: true, legendPos: "b", legendFontSize: 14, legendColor: HEX.texto, ...ejes,
  });
  cifra(s, 8.6, 2.0, 3.85, "94.5%", "de los aciertos de la decisión perfecta, en binarias", S.verdeOsc, 36);
  tarjeta(s, 8.6, 3.55, 3.85, 1.25, "Igual que Lomb–Scargle", "Etapa 1 en pulsantes: 96.9% y 97.5%, frente a 96.5% y 96.8%.", S.agua, 14);
  tarjeta(s, 8.6, 5.0, 3.85, 1.25, "Fallan las curvas casi sinusoidales", "41 de las 80 elipsoidales van a la rama de pulsantes.", S.naranja, 14);
  fuente(s, "3000 binarias, 1500 Cefeidas y 1500 RR Lyrae de OGLE");
  s.addNotes("Primero, la etapa 1 sobre pulsantes, con exactamente la misma configuración que en binarias: 96.9% en Cefeidas y 97.5% en RR Lyrae, frente a 96.5% y 96.8% de Lomb–Scargle; McNemar no encuentra diferencias, p de 0.40 y 0.14. La combinación no degrada a Lomb–Scargle donde ya funciona. Con la decisión de rama analítica, el método unificado obtiene 72.2% en binarias, 96.3% en Cefeidas y 94.8% en RR Lyrae: en binarias conserva el 94.5% de lo que lograría sabiendo el tipo. Los errores de la decisión se concentran en las elipsoidales, de curva casi sinusoidal. En las 4000 curvas agregadas después de fijar el umbral el resultado se mantiene. Unos 55 segundos.");

  // =====================================================================
  // Resultados: sinteticas
  // =====================================================================
  s = nueva("RESULTADOS", "Resultados", "En curvas sintéticas, la corrección por ruido vuelve robusta la decisión de rama");
  s.addChart(pres.charts.BAR, [{ name: "Caída", labels: ["Decisión perfecta", "Asimetría corregida", "Regresión logística (OGLE)", "Asimetría sin corregir"], values: [11.9, 12.2, 17.5, 33.6] }], {
    x: 0.89, y: 2.5, w: 7.2, h: 3.9, barDir: "bar", barGapWidthPct: 45,
    chartColors: ["D3D2CC", HEX.verdeOsc, HEX.agua, HEX.naranja],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", dataLabelFontSize: 16, dataLabelColor: HEX.tinta,
    valAxisMinVal: 0, valAxisMaxVal: 40, valAxisMajorUnit: 10, valAxisLabelFontSize: 13, catAxisLabelFontSize: 14, catAxisOrientation: "maxMin",
    showLegend: false, ...ejes,
  });
  s.addText("Caída de aciertos en binarias al pasar de SNR = 50 a SNR = 4, en puntos", { ...TXT, x: 0.89, y: 2.0, w: 7.2, h: 0.35, fontSize: 16, bold: true, color: S.tinta });
  cifra(s, 8.6, 2.0, 3.85, "80.8% vs 59.4%", "binarias con SNR = 4: asimetría corregida frente a sin corregir", S.verdeOsc, 30);
  tarjeta(s, 8.6, 3.75, 3.85, 1.75, "Pero con el 25% de los puntos", "Lomb–Scargle supera al producto de rangos: 74.2% frente a 70.8% en binarias.", S.naranja, 15);
  fuente(s, "6480 curvas sintéticas: 720 plantillas × SNR 4, 25, 50 × 25%, 50%, 100% de los puntos");
  s.addNotes("Las curvas sintéticas tienen periodo conocido y permiten variar el ruido y el número de puntos sin cambiar nada más. El gráfico muestra cuánto cae la tasa de aciertos en binarias al pasar de ruido bajo a ruido alto, con todos los puntos. Sin corregir, la asimetría colapsa como predice la dilución: con SNR de 4, un tercio de las binarias va a la rama equivocada y el acierto cae a 59.4%. Corregida, cae casi lo mismo que la decisión perfecta y obtiene 80.8%. La regresión logística entrenada con OGLE se degrada fuera de sus condiciones de entrenamiento. El matiz importante: con el 25% de los puntos, unos 126, la grilla de 70 celdas de la entropía queda con menos de dos puntos por celda y Lomb–Scargle es superior, una diferencia significativa. Con el 100% de los puntos ambos empatan. Unos 65 segundos.");

  // =====================================================================
  // Resultados: TESS
  // =====================================================================
  s = nueva("RESULTADOS", "Resultados", "En TESS, las dos etapas se transfieren, pero la decisión de rama pierde las binarias W UMa");
  const gruposT = ["Algol", "β Lyrae", "W UMa", "Cefeidas", "RR Lyrae"];
  s.addChart(pres.charts.BAR, [
    { name: "Decisión perfecta", labels: gruposT, values: [59.2, 78.3, 90.8, 82.8, 97.2] },
    { name: "Método unificado", labels: gruposT, values: [59.2, 80.8, 41.7, 80.6, 97.2] },
  ], {
    x: 0.89, y: 2.0, w: 7.2, h: 4.6, barDir: "col", barGapWidthPct: 55,
    chartColors: ["D3D2CC", HEX.verdeOsc], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0", dataLabelFontSize: 13, dataLabelColor: HEX.tinta,
    valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 20, valAxisLabelFontSize: 13, catAxisLabelFontSize: 14,
    showValAxisTitle: true, valAxisTitle: "Aciertos (%)", valAxisTitleFontSize: 14, valAxisTitleColor: HEX.texto,
    showLegend: true, legendPos: "b", legendFontSize: 14, legendColor: HEX.texto, ...ejes,
  });
  cifra(s, 8.6, 2.0, 3.85, "76.1% vs 76.4%", "binarias con decisión perfecta: TESS frente a OGLE, sin ajustes", S.verdeOsc, 30);
  tarjeta(s, 8.6, 3.6, 3.85, 1.25, "W UMa: asimetría mediana 0.45", "Por debajo del umbral: el 55% va a la rama de pulsantes.", S.naranja, 14);
  tarjeta(s, 8.6, 5.05, 3.85, 1.25, "Algol: P₀ ya es el periodo", "La cadencia densa resuelve ambos eclipses y la etapa 2 lo duplica.", S.amarillo, 14);
  fuente(s, "720 estrellas de TESS, un sector · binarias: Prša et al. (2022); pulsantes: VSX");
  s.addNotes("TESS es la prueba más independiente: otro instrumento, otra banda y una cadencia casi continua, con todos los parámetros fijos. Con la rama bien elegida, las binarias alcanzan 76.1%, prácticamente lo mismo que en OGLE: el esquema de dos etapas se transfiere sin ajustes. En pulsantes, la etapa 1 vuelve a igualar a Lomb–Scargle. El método completo obtiene 60.6% en binarias, 15.5 puntos menos que la decisión perfecta, por dos causas identificables. Las W UMa, que incluyen elipsoidales, tienen curvas casi sinusoidales y asimetría mediana 0.45, justo bajo el umbral. En las Algol, la cadencia densa permite encontrar directamente el periodo orbital, y la etapa 2 lo duplica porque nunca elige n igual a 1. En las binarias, el producto de rangos y Lomb–Scargle no difieren significativamente: 76.1% frente a 73.9%, p de 0.077. Unos 65 segundos.");

  // =====================================================================
  // Discusion: regimenes
  // =====================================================================
  pres.addSection({ title: "Discusión" });
  s = nueva("DISCUSION", "Discusión", "La ventaja de la combinación sobre Lomb–Scargle depende del régimen de los datos");
  const thd = (t) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: HEX.verdeOsc } } });
  const gana = (t) => ({ text: t, options: { bold: true, color: HEX.verdeOsc } });
  const pierde = (t) => ({ text: t, options: { bold: true, color: HEX.naranja } });
  s.addTable([
    [thd("Régimen"), thd("Producto de rangos"), thd("Lomb–Scargle"), thd("p, McNemar")],
    ["Binarias de OGLE", gana("76.4%"), "72.4%", "8.7 × 10⁻¹⁸"],
    ["Cefeidas · RR Lyrae de OGLE", "96.9% · 97.5%", "96.5% · 96.8%", "0.40 · 0.14"],
    ["Binarias sintéticas (100%)", "90.8%", "90.6%", "0.68"],
    ["Binarias sintéticas (25%)", "70.8%", pierde("74.2%"), "6.8 × 10⁻⁴"],
    ["Binarias de TESS", "76.1%", "73.9%", "0.077"],
  ], { x: 0.89, y: 2.0, w: 7.5, colW: [2.75, 1.95, 1.5, 1.3], fontSize: 14, color: HEX.tinta, fontFace: THEME.bodyFontFace,
    border: { type: "solid", pt: 0.75, color: "D3D2CC" }, fill: { color: HEX.tarjeta }, rowH: 0.5, valign: "middle", margin: 0.06 });
  s.addText("Decisión de rama perfecta y regla de la etapa 2 en binarias; entre paréntesis, fracción de los puntos.", { ...TXT, x: 0.89, y: 5.12, w: 7.5, h: 0.32, fontSize: 13, color: S.texto });
  tarjeta(s, 8.75, 2.0, 3.7, 2.15, "Por qué gana en OGLE", "Con cadencia diaria y periodos de 3 a 100 d, el máximo de Lomb–Scargle cae en picos espurios que la entropía condicional no comparte.", S.verde, 14);
  tarjeta(s, 8.75, 4.35, 3.7, 2.15, "Límites", "Los periodos de referencia no son una verdad absoluta, la grilla llega a 100 d y el costo es de unos 6 s por estrella.", S.naranja, 14);
  s.addText("Con pocos puntos, la grilla de 70 celdas de la entropía queda casi vacía y Lomb–Scargle es superior.", { ...TXT, x: 0.89, y: 5.65, w: 7.5, h: 0.8, fontSize: 16, color: S.tinta });
  fuente(s, "McNemar (1947); 3000 binarias de OGLE, 6480 curvas sintéticas y 720 estrellas de TESS");
  s.addNotes("Reunimos en una tabla la comparación del producto de rangos con Lomb–Scargle en cada régimen, siempre con la decisión de rama perfecta para aislar la búsqueda global. Solo en las binarias de OGLE la combinación gana con significancia. En las pulsantes de OGLE, en las sintéticas con todos los puntos y en TESS, empatan. Con el 25% de los puntos, Lomb–Scargle gana. La interpretación: la combinación mejora a Lomb–Scargle cuando su error proviene de picos espurios que la entropía no comparte, lo que ocurre con la cadencia diaria y los periodos de 3 a 100 d de OGLE; con cadencia densa, como en TESS, el máximo de Lomb–Scargle ya es confiable, y con pocos puntos la entropía pierde resolución. Límites: los periodos de referencia vienen de otros métodos, la grilla excluye periodos mayores a 100 d y el costo es de unos 6 s por estrella, mucho mayor que el de Lomb–Scargle solo. Unos 75 segundos.");

  // =====================================================================
  // Discusion: analitico vs supervisado
  // =====================================================================

  s = nueva("DISCUSION", "Discusión", "Las alternativas supervisadas ganan en OGLE, pero pierden su ventaja fuera de él");
  const th = (t) => ({ text: t, options: { bold: true, color: HEX.fondo === undefined ? "FFFFFF" : "FFFFFF", fill: { color: HEX.verdeOsc } } });
  s.addTable([
    [th("Componente"), th("Analítica"), th("Supervisada"), th("Prueba")],
    ["Decisión de rama, binarias OGLE", "72.2%", "74.0%", "OGLE, validación cruzada"],
    ["Selección del múltiplo, binarias OGLE", "76.4%", "79.7%", "OGLE, validación cruzada"],
    ["Selección del múltiplo, sintéticas", "82.0%", "82.1%", "Fuera de OGLE"],
    ["Caída con el ruido, decisión de rama", "12.2 puntos", "17.5 puntos", "Fuera de OGLE"],
  ], { x: 0.89, y: 2.1, w: 11.56, colW: [4.4, 2.1, 2.1, 2.96], fontSize: 16, color: HEX.tinta, fontFace: THEME.bodyFontFace,
    border: { type: "solid", pt: 0.75, color: "D3D2CC" }, fill: { color: HEX.tarjeta }, rowH: 0.55, valign: "middle", margin: 0.08 });
  s.addText("Sus indicadores más importantes dependen de la cadencia y del ruido del cartografiado de entrenamiento; por eso se adoptaron las reglas analíticas.",
    { ...TXT, x: 0.89, y: 5.4, w: 11.56, h: 0.8, fontSize: 16, color: S.texto });
  fuente(s, "Regresión logística con 10 indicadores; gradient boosting con 36 indicadores");
  s.addNotes("Segundo punto de discusión: analítico frente a supervisado. Se probaron dos alternativas entrenadas con los periodos de OGLE: una regresión logística que decide la rama y un gradient boosting que predice el múltiplo. En OGLE, con validación cruzada, ambas ganan: 74.0% frente a 72.2% y 79.7% frente a 76.4%. Fuera de OGLE la ventaja desaparece: en sintéticas el selector supervisado empata con la regla analítica y la regresión logística cae más con el ruido. Sus indicadores dependen de la cadencia y del ruido del cartografiado de entrenamiento. Por eso se adoptaron las reglas analíticas, que además son interpretables. Unos 45 segundos.");


  // =====================================================================
  // Conclusiones: trabajo futuro
  // =====================================================================
  pres.addSection({ title: "Conclusiones" });
  s = nueva("CONCLUSIONES", "Conclusiones", "Las extensiones pendientes apuntan a la decisión de rama y a cadencias más dispersas");
  const fut = [
    [ICB.forma, HEX.verde, "Permitir n = 1", "Un criterio morfológico: si el plegado en P₀ ya muestra dos mínimos distintos, P₀ es el periodo."],
    [ICB.simetria, HEX.agua, "Asimetría y |sin φ₂₁|", "Sumar la simetría temporal del plegado para separar curvas casi sinusoidales."],
    [ICB.puntos, HEX.amarillo, "Peso según el número de puntos", "Dar menos peso a la entropía cuando su grilla queda casi vacía."],
    [ICB.vvv, HEX.verdeOsc, "Ruido correlacionado y VVV/VVVX", "Pocas épocas en banda Ks: ambas etapas deben reajustarse."],
  ];
  for (let i = 0; i < 4; i++) {
    const x = 0.89 + (i % 2) * 5.89, y = 2.05 + Math.floor(i / 2) * 2.2;
    s.addShape(pres.shapes.RECTANGLE, { x, y, w: 5.67, h: 1.95, fill: { color: S.tarjeta }, line: { type: "none" } });
    circuloIcono(s, x + 0.3, y + 0.35, 0.7, fut[i][0], fut[i][1]);
    s.addText(fut[i][2], { ...TXT, x: x + 1.25, y: y + 0.3, w: 4.2, h: 0.38, fontSize: 18, bold: true, color: S.tinta });
    s.addText(fut[i][3], { ...TXT, x: x + 1.25, y: y + 0.75, w: 4.2, h: 1.1, fontSize: 15, color: S.texto });
  }
  s.addNotes("Las dos causas de pérdida en TESS tienen extensiones analíticas propuestas. Permitir n igual a 1 cuando el plegado ya muestra dos mínimos de profundidad distinta. Combinar la asimetría con el módulo del seno de phi 21, que mide la simetría temporal del plegado y que en OGLE separa casi tan bien. Ajustar el peso de cada criterio según el número de puntos, por lo visto en sintéticas. Y quedan la prueba con ruido correlacionado y la aplicación a VVV/VVVX, cuya cadencia dispersa y su banda Ks exigen reajustar ambas etapas. Para que TESS siga siendo una prueba independiente, estas extensiones deben diseñarse con OGLE y sintéticas. Unos 35 segundos.");

  // =====================================================================
  // Conclusiones
  // =====================================================================
  s = pres.addSlide({ masterName: "OSCURA", sectionTitle: "Conclusiones" });
  s.addText("7 · CONCLUSIONES", { ...TXT, x: 0.89, y: 0.62, w: 8, h: 0.3, fontSize: 13, bold: true, color: S.amarillo, charSpacing: 2 });
  s.addText("La combinación mejora a Lomb–Scargle cuando sus errores no los comparte la entropía", { placeholder: "title" });
  const concl = [
    "Lomb–Scargle y la mínima entropía fallan por razones distintas: la forma de la curva y la cadencia.",
    "En 3000 binarias de OGLE, el método híbrido acierta en el 76.4%, frente al 72.4% de Lomb–Scargle (p < 10⁻¹⁷).",
    "Fuera de OGLE la ventaja desaparece, y con muy pocos puntos Lomb–Scargle es superior.",
    "Las dos etapas se transfieren a TESS sin ajustes; el eslabón débil es la decisión de rama en curvas casi sinusoidales.",
  ];
  for (let i = 0; i < 4; i++) {
    const y = 2.6 + i * 0.88;
    s.addText(String(i + 1), { ...TXT, x: 0.89, y, w: 0.45, h: 0.45, fontSize: 24, color: S.amarillo, fontFace: THEME.headFontFace });
    s.addText(concl[i], { ...TXT, x: 1.5, y: y + 0.02, w: 10.2, h: 0.75, fontSize: 18, color: S.fondo });
  }
  s.addText("Preguntas", { ...TXT, x: 9.5, y: 6.25, w: 2.95, h: 0.45, fontSize: 22, color: S.amarillo, fontFace: THEME.headFontFace, align: "right" });
  s.addNotes("Cerrar con la respuesta a la pregunta: sí, con matices. Leer los cuatro mensajes, una frase cada uno; cada uno responde a un objetivo específico. Agradecer al director y a los jurados, y abrir las preguntas. Esta diapositiva se deja proyectada durante las preguntas. Unos 50 segundos.");

  // =====================================================================
  // Respaldo
  // =====================================================================
  pres.addSection({ title: "Respaldo" });
  s = nueva("RESPALDO", "Respaldo", "En TESS, cada tipo de fallo deja una huella reconocible en el plegado");
  await imgFit(s, P("Tesis", "img", "curvas_tess_fallos.png"), 0.89, 1.95, 6.2, 4.75,
    "Curvas de TESS plegadas con el periodo de catálogo y con el del método: binaria Algol duplicada, Cefeida triplicada y binaria W UMa en la mitad del periodo", "left");
  tarjeta(s, 7.5, 2.05, 4.95, 1.3, "(a) Algol TIC 232965249", "P₀ ya era el periodo orbital; la etapa 2 lo duplica.", S.amarillo, 14);
  tarjeta(s, 7.5, 3.55, 4.95, 1.3, "(b) Cefeida TW CMa", "Unos 3.5 ciclos en el sector; asimetría 0.59 y periodo triplicado.", S.agua, 14);
  tarjeta(s, 7.5, 5.05, 4.95, 1.3, "(c) W UMa TIC 32543789", "Asimetría 0.35, bajo el umbral: conserva P/2.", S.naranja, 14);
  fuente(s, "Curvas de un sector de TESS, productos SPOC y TESS-SPOC");
  s.addNotes("Diapositiva de respaldo. Muestra un fallo representativo de cada uno de los tres efectos de la cadencia en TESS.");

  s = nueva("RESPALDO", "Respaldo", "La ganancia del método híbrido se concentra en binarias de 3 a 100 d");
  await imgFit(s, P("Tesis", "img", "hibrido_aciertos_por_periodo.png"), 0.89, 1.95, 8.0, 4.75,
    "Tasa de aciertos por rango de periodo catalogado para Lomb–Scargle con la regla híbrida y para el producto de rangos con la regla híbrida", "left");
  cifra(s, 9.3, 2.1, 3.15, "72.1% vs 65.7%", "entre 3 y 10 d (1071 binarias)", S.verdeOsc, 28);
  s.addText("Para periodos menores a 3 d, ambos superan el 87% y casi no difieren.", { ...TXT, x: 9.3, y: 3.7, w: 3.15, h: 1.0, fontSize: 15, color: S.texto });
  fuente(s, "3000 binarias de OGLE");
  s.addNotes("Diapositiva de respaldo. En periodos largos los eclipses ocupan una fracción menor del ciclo, la potencia de Lomb–Scargle se reparte entre armónicos y su máximo cae más a menudo en picos espurios, que es el error que corrige la entropía condicional.");

  s = nueva("RESPALDO", "Respaldo", "Referencias");
  const refs = [
    "Breitling, R., Armengaud, P., Amtmann, A., & Herzyk, P. 2004, FEBS Letters, 573, 83",
    "Cincotta, P. M., Méndez, M., & Núñez, J. A. 1995, ApJ, 449, 231",
    "Dubath, P., Rimoldini, L., Süveges, M., et al. 2011, MNRAS, 414, 2602",
    "Elizabethson, A., Serna, J., García-Varela, A., Hernández, J., & Cabrera-García, J. F. 2023, AJ, 166, 189",
    "Graham, M. J., Drake, A. J., Djorgovski, S. G., Mahabal, A. A., & Donalek, C. 2013a, MNRAS, 434, 2629",
    "Graham, M. J., Drake, A. J., Djorgovski, S. G., et al. 2013b, MNRAS, 434, 3423",
    "Henao, S. 2021, trabajo de grado, Universidad de los Andes",
    "Lomb, N. R. 1976, Ap&SS, 39, 447",
    "McNemar, Q. 1947, Psychometrika, 12, 153",
    "Pawlak, M., Soszyński, I., Udalski, A., et al. 2016, AcA, 66, 421",
    "Pérez-Ortiz, M. F., García-Varela, A., Quiroz, A. J., Sabogal, B. E., & Hernández, J. 2017, A&A, 605, A123",
    "Prša, A., Kochoska, A., Conroy, K. E., et al. 2022, ApJS, 258, 16",
    "Scargle, J. D. 1982, ApJ, 263, 835",
    "Schwarz, G. 1978, The Annals of Statistics, 6, 461",
    "Soszyński, I. 2024, Contributions of the Astronomical Observatory Skalnaté Pleso, 54, 234",
    "Soszyński, I., & OGLE Team, s.f., OGLE Atlas of Variable Star Light Curves, https://ogle.astrouw.edu.pl/atlas/",
    "Watson, C. L., Henden, A. A., & Price, A. 2006, Society for Astronomical Sciences Annual Symposium, 25, 47",
    "Wilson, E. B. 1927, Journal of the American Statistical Association, 22, 209",
    "Zechmeister, M., & Kürster, M. 2009, A&A, 496, 577",
  ];
  s.addText(refs.map((r, i) => ({ text: r, options: { breakLine: i < refs.length - 1 } })),
    { ...TXT, x: 0.89, y: 2.0, w: 11.56, h: 4.7, fontSize: 12, color: S.texto, paraSpaceAfter: 2 });
  s.addNotes("Diapositiva de respaldo con las fuentes citadas en la presentación.");

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("Escrito:", OUT);
}

main().catch((e) => { console.error(e); process.exit(1); });
