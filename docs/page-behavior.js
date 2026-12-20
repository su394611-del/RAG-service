(() => {
  'use strict';
function flashLabel(btn,text){if(!btn.dataset.label){btn.dataset.label=btn.textContent;btn.dataset.aria=btn.getAttribute('aria-label')||'';}clearTimeout(Number(btn.dataset.timer));btn.textContent=text;btn.setAttribute('aria-label',text);btn.dataset.timer=String(setTimeout(()=>{btn.textContent=btn.dataset.label;if(btn.dataset.aria)btn.setAttribute('aria-label',btn.dataset.aria);else btn.removeAttribute('aria-label');},1800));}
for (const button of document.querySelectorAll('[data-copy-target]')) {
    button.addEventListener('click', async () => {
      const target = document.getElementById(button.dataset.copyTarget);
      if (!target) return;
      const text = target.textContent;
      try {
        if (navigator.clipboard && window.isSecureContext) {
          await navigator.clipboard.writeText(text);
        } else {
          const area = document.createElement('textarea');
          area.value = text; area.style.position = 'fixed'; area.style.opacity = '0';
          document.body.appendChild(area); area.select();
          if (!document.execCommand('copy')) throw new Error('Copy unavailable');
          area.remove();
        }
        flashLabel(button, 'Copied ✓');
      } catch (error) { flashLabel(button, 'Select & copy'); }
    });
  }
  const mobileMenu = document.querySelector('.mobilemenu');
  if (mobileMenu) mobileMenu.querySelectorAll('a').forEach(a => a.addEventListener('click', () => { mobileMenu.open = false; }));
})();
