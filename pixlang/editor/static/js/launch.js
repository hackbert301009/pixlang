// Turns the launch secret in the address (#launch=...) into the editor's session cookie.
// The fragment is never sent to the server, so the secret stays out of request logs and
// Referer headers; it travels once, in the body of a same-origin POST.

const status = document.getElementById("launch-status");
const found = /^#launch=([A-Za-z0-9_-]+)$/.exec(location.hash);

if (found) {
  history.replaceState(null, "", location.pathname + location.search);
  fetch("/launch", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ secret: found[1] }),
  }).then((response) => {
    if (response.ok) location.reload();
    else if (status) status.textContent = "The code in this address is not the one this editor printed. Use the address from your terminal.";
  }).catch(() => {
    if (status) status.textContent = "The editor is not reachable.";
  });
}
