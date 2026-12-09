'use strict';

const extensionApi = globalThis.browser ?? globalThis.chrome;
const button = document.getElementById('download');
const statusText = document.getElementById('status');

async function configurePopup() {
    const [tab] = await extensionApi.tabs.query({active: true, currentWindow: true});
    if (!tab?.id || !/^https?:\/\//.test(tab.url || '')) throw new Error('Open the SHARP upload page first.');
    const [{result}] = await extensionApi.scripting.executeScript({
        target: {tabId: tab.id},
        func: () => Boolean(document.getElementById('photoArchive')),
    });
    if (!result) throw new Error('Open the SHARP upload page first.');

    const url = new URL(tab.url);
    const match = url.protocol + '//' + url.hostname + '/*';
    const key = 'sharp:' + url.origin;
    const id = 'sharp-' + btoa(url.origin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
    button.disabled = false;
    button.addEventListener('click', async () => {
        button.disabled = true;
        try {
            const granted = await extensionApi.permissions.request({origins: [match]});
            if (!granted) {
                statusText.textContent = 'Site access was declined.';
                return;
            }
            const scripts = await extensionApi.scripting.getRegisteredContentScripts({ids: [id]});
            if (!scripts.length) {
                await extensionApi.scripting.registerContentScripts([{
                    id, matches: [match], js: ['content.js'], runAt: 'document_idle', persistAcrossSessions: true,
                }]);
            }
            await extensionApi.storage.local.set({[key]: true});
            await extensionApi.scripting.executeScript({target: {tabId: tab.id}, files: ['content.js']});
            statusText.textContent = 'Enabled. Download folder will appear on this SHARP address.';
        } catch (error) {
            statusText.textContent = error.message;
        } finally {
            button.disabled = false;
        }
    });
}

button.disabled = true;
configurePopup().catch(error => { statusText.textContent = error.message; });
