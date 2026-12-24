// "Ask the RAG service": sends a question to the Hugging Face Space and shows the matching passages.
// Nothing contacts Hugging Face until the visitor presses Ask.
(function () {
  'use strict';
  var root = document.getElementById('rag-demo');
  if (!root || !window.fetch) return;
  var API = root.getAttribute('data-api') + '/ask';
  var form = root.querySelector('form'), input = form.elements.question, button = form.querySelector('[type=submit]');
  var status = root.querySelector('.rag-status'), result = root.querySelector('.rag-result');
  var WAIT = 10000, TRIES = 30; // a sleeping Space can take a few minutes to start
  var EXAMPLES = {
    wiki: ['Who invented the voltaic pile?', 'Who was the 16th president of the United States?'],
    tenant_a: ['What are the API rate limits?', 'How much does the Pro plan cost?'],
    tenant_b: ['What export formats are supported?', 'How is data encrypted?']
  };
  var NAMES = { wiki: 'Wikipedia', tenant_a: 'Tenant A', tenant_b: 'Tenant B' };
  // Random id for this page view only, so the cache is never shared between visitors.
  var session = Array.from(crypto.getRandomValues(new Uint8Array(16)), function (b) { return ('0' + b.toString(16)).slice(-2); }).join('');

  function tenant() { return form.elements.tenant.value; }
  function setStatus(text, error) { status.textContent = text; status.classList.toggle('is-error', !!error); }
  function pause(ms) { return new Promise(function (ok) { setTimeout(ok, ms); }); }
  function add(parent, tag, text) { var el = document.createElement(tag); el.textContent = text; parent.appendChild(el); return el; }

  function post(body, tries) {
    return fetch(API, { method: 'POST', credentials: 'omit', headers: { 'Content-Type': 'application/json' }, body: body,
      signal: AbortSignal.timeout ? AbortSignal.timeout(60000) : undefined })
      .then(function (r) {
        if (r.ok) return r.json();
        var e = new Error(r.status === 429 ? 'Too many questions at once. Please wait a minute and try again.'
          : 'The demo server returned an error (HTTP ' + r.status + ').');
        e.final = r.status < 500 && r.status !== 404;
        throw e;
      })
      .catch(function (e) { // a sleeping Space answers with 5xx or without CORS headers until it is up
        if (e.final) throw e;
        if (tries >= TRIES) throw new Error('The demo server is not responding. Try again later, or use Colab below.');
        setStatus('Waking up the demo server. This can take a few minutes if nobody has used it for two days…');
        return pause(WAIT).then(function () { return post(body, tries + 1); });
      });
  }

  function show(data, who) {
    result.textContent = '';
    add(result, 'p', data.answer).className = 'rag-answer';
    var meta = [NAMES[who], data.cached ? 'from the semantic cache' : data.blocked ? 'stopped by the prompt-injection check' : 'searched just now',
      Math.max(1, Math.round(data.latency_ms)) + ' ms on the server'];
    if (data.pii_redacted.length) meta.push('removed from your question: ' + data.pii_redacted.join(', ').replace(/_/g, ' '));
    add(result, 'p', meta.join(' · ')).className = 'rag-meta';
    if (data.passages.length) {
      var list = document.createElement('ol');
      data.passages.forEach(function (p) {
        var li = document.createElement('li');
        add(li, 'strong', p.id + ' · similarity ' + p.score.toFixed(2));
        add(li, 'span', p.text);
        list.appendChild(li);
      });
      result.appendChild(list);
    }
    result.hidden = false;
  }

  function examples() {
    var box = root.querySelector('.rag-examples');
    box.textContent = '';
    EXAMPLES[tenant()].forEach(function (q) {
      var b = add(box, 'button', q);
      b.type = 'button';
      b.addEventListener('click', function () { input.value = q; input.focus(); });
    });
  }

  form.addEventListener('change', function (e) { if (e.target.name === 'tenant') examples(); });
  form.addEventListener('submit', function (e) {
    e.preventDefault();
    if (button.disabled) return;
    var question = input.value.trim(), who = tenant();
    if (!question) { setStatus('Type a question first.', true); input.focus(); return; }
    button.disabled = true;
    result.hidden = true;
    setStatus('Searching ' + NAMES[who] + '…');
    post(JSON.stringify({ question: question, tenant: who, session: session }), 0)
      .then(function (data) { show(data, who); setStatus('Done.'); })
      .catch(function (err) { setStatus(err.message || 'The request failed. Please try again.', true); })
      .then(function () { button.disabled = false; });
  });
  examples();
  root.hidden = false;
})();
