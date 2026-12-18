(() => {
  "use strict";
  let localRoutes = null;
  const trackCategoryById = {
    "9014": "/summertraining/modulesSumm.php?catID=501",
    "9015": "/summertraining/modulesSumm.php?catID=501",
    "9016": "/summertraining/modulesSumm.php?catID=501",
    "9017": "/summertraining/modulesSumm.php?catID=502",
    "9003": "/summertraining/modulesSumm.php?catID=502",
    "9004": "/summertraining/modulesSumm.php?catID=502",
    "9018": "/summertraining/modulesSumm.php?catID=502",
    "9019": "/summertraining/modulesSumm.php?catID=503",
    "9020": "/summertraining/modulesSumm.php?catID=503",
    "9021": "/summertraining/modulesSumm.php?catID=503",
    "9001": "/summertraining/modulesSumm.php?catID=503",
    "9010": "/summertraining/modulesSumm.php?catID=503",
    "9022": "/summertraining/modulesSumm.php?catID=504",
    "9023": "/summertraining/modulesSumm.php?catID=504",
    "9024": "/summertraining/modulesSumm.php?catID=504",
    "9025": "/summertraining/modulesSumm.php?catID=505",
    "9026": "/summertraining/modulesSumm.php?catID=505",
    "9027": "/summertraining/modulesSumm.php?catID=506",
    "9030": "/summertraining/modulesSumm.php?catID=506",
    "9028": "/summertraining/modulesSumm.php?catID=506",
    "9029": "/summertraining/modulesSumm.php?catID=506",
    "9031": "/summertraining/modulesSumm.php?catID=507",
    "9007": "/summertraining/modulesSumm.php?catID=507",
    "9013": "/summertraining/modulesSumm.php?catID=508",
    "9032": "/summertraining/modulesSumm.php?catID=508",
    "9033": "/summertraining/modulesSumm.php?catID=508",
    "11001": "/erp/courses.php?catID=701",
  };

  const ready = Promise.all([
    fetch("/nti-routes.json").then(r => (r.ok ? r.json() : null)).catch(() => null),
    fetch("/track-codes.json").then(r => (r.ok ? r.json() : null)).catch(() => null),
  ]).then(([routesData, tracksData]) => {
    if (routesData && typeof routesData === "object") localRoutes = routesData;
    if (Array.isArray(tracksData)) {
      for (const entry of tracksData) {
        const id = entry?.dataTarget;
        const cat = entry?.categoryPath;
        if (typeof id !== "string" || typeof cat !== "string") continue;
        if (!trackCategoryById[id] || (!cat.includes("coursescrloc") && trackCategoryById[id].includes("coursescrloc"))) {
          trackCategoryById[id] = cat;
        }
      }
    }
  });

  function resolve(value, allowExternal = false) {
    if (typeof value !== "string" || !value) return null;
    try {
      const url = new URL(value, location.origin);
      if (!["https:", "http:"].includes(url.protocol) || url.username || url.password) return null;
      const isNti =
        url.origin === location.origin ||
        url.hostname === "nti.sci.eg" ||
        url.hostname.endsWith(".nti.sci.eg");
      if (!isNti) return allowExternal ? url : null;
      const local = new URL(url.pathname + url.search + url.hash, location.origin);
      const mod = /^\/(?:dey|eta|erp|summertraining)\/(?:pages\/)?modules\/([1-9]\d*)\.html$/i.exec(local.pathname);
      const hashTrack = /^#track-([1-9]\d*)$/.exec(local.hash);
      const trackId = mod?.[1] || hashTrack?.[1];
      if (trackId && trackCategoryById[trackId]) {
        const cat = new URL(trackCategoryById[trackId], location.origin);
        local.pathname = cat.pathname;
        local.search = cat.search;
        local.hash = "#track-" + trackId;
      }
      if (localRoutes) {
        const mapped = localRoutes[local.pathname + local.search] || localRoutes[local.pathname];
        if (mapped) {
          const resolved = new URL(mapped, location.origin);
          local.pathname = resolved.pathname;
          local.search = resolved.search;
        }
      }
      return local;
    } catch { return null; }
  }

  window.ntiLocalLinks = { ready, resolve };
})();
