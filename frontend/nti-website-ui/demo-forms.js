const main = document.querySelector("main");
const kind = main.dataset.kind;
const track = document.querySelector("#track");
const trackName = sessionStorage.getItem("nti-demo-selected-track");
if (kind === "Apply for a track" && trackName) {
  track.textContent = "Selected track · " + trackName;
  track.hidden = false;
}
const messages = {
  "Sign in": "Demo sign-in completed.",
  "Create a profile": "Demo profile created.",
  "Apply for a track": "Demo application submitted."
};
main.querySelector("form").addEventListener("submit", event => {
  event.preventDefault();
  if (kind === "Sign in") {
    const secure = location.protocol === "https:" ? "; Secure" : "";
    const pending = document.cookie.match(/(?:^|; )nti-demo-apply=([^;]*)/)?.[1];
    document.cookie = "nti-demo-signed-in=1; Path=/; SameSite=Lax" + secure;
    if (pending) {
      document.cookie = "nti-demo-apply=; Path=/; Max-Age=0; SameSite=Lax" + secure;
      const next = decodeURIComponent(pending);
      if (/^\/(?:dey\/modReg(?:4m|6m|cr|ev)|eta\/modReghu)\.php$/.test(next)) {
        location.assign(next);
        return;
      }
    }
  }
  const result = document.querySelector("#result");
  result.textContent = messages[kind] + " No information was sent.";
  result.hidden = false;
  event.submitter.disabled = true;
});
