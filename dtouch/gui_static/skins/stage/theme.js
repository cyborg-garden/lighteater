// Light or dark before the first paint, so the page never flashes the wrong
// one. "auto" (the default) follows the system. A plain script, not a
// module: it has to run before the page is drawn.
(function () {
  var pick = 'auto';
  try { pick = localStorage.getItem('stage.theme') || 'auto'; } catch (e) { /* private window */ }
  if (pick === 'light' || pick === 'dark') document.documentElement.dataset.theme = pick;
}());
