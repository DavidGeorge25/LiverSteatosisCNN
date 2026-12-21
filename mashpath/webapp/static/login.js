// The sign-in form. Posts the password once, then reloads into the app itself.
const form = document.getElementById('form');
const err = document.getElementById('err');
const go = document.getElementById('go');

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  err.hidden = true;
  go.disabled = true;
  go.textContent = 'Signing in\u2026';
  try {
    const r = await fetch('/api/login', {
      method: 'POST',
      headers: {'X-MASHPath': '1', 'Content-Type': 'application/json'},
      body: JSON.stringify({
        user: document.getElementById('user').value,
        password: document.getElementById('password').value,
      }),
    });
    if (r.ok) { location.replace(location.pathname === '/login' ? '/' : location.href); return; }
    const d = await r.json().catch(() => ({}));
    err.textContent = d.error || 'Could not sign in.';
    err.hidden = false;
    document.getElementById('password').value = '';
    document.getElementById('password').focus();
  } catch {
    err.textContent = 'Could not reach the server.';
    err.hidden = false;
  }
  go.disabled = false;
  go.textContent = 'Sign in';
});
