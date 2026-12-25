// Prints the examples of the Help page (web/help.js), one per line, by rendering it with small stand-ins for the browser.
const fs = require('fs'), path = require('path');
global.GR = { tex: s => s, E: s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;') };
global.EDITION = require('../../web/edition.js'); global.Arch = require('../../web/arch.js'); global.document = { getElementById: () => null, title: '' }; global.scrollTo = () => {};
const main = { querySelector: () => ({}) };
const Help = new Function(fs.readFileSync(path.join(__dirname, '../../web/help.js'), 'utf8') + '; return Help')();
Help.open(main, '');
const un = s => s.replace(/&quot;/g, '"').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&');
for (const m of main.innerHTML.matchAll(/href="#solve\/([^"]*)" data-run/g)) console.log(un(decodeURIComponent(un(m[1]))));
