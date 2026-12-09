(async () => {
    const extensionApi = globalThis.browser ?? globalThis.chrome;
    const key = 'sharp:' + location.origin;
    const preferences = await extensionApi.storage.local.get(key);
    if (!preferences[key]) return false;

    const form = document.getElementById('photoArchive');
    const files = document.getElementById('photoArchiveFiles');
    const folder = document.getElementById('photoArchiveFolder');
    if (!form || !files || !folder) return false;
    if (document.getElementById('sharp-extension-download-folder')) return true;

    const button = document.createElement('button');
    button.type = 'button';
    button.id = 'sharp-extension-download-folder';
    button.className = 'btn btn-secondary';
    button.textContent = 'Download folder';
    form.prepend(button);
    button.addEventListener('click', async event => {
        if (!event.isTrusted || form.hidden || !files.value) return;
        const status = document.getElementById('statusText');
        button.disabled = true;
        try {
            const result = await extensionApi.runtime.sendMessage({
                type: 'sharp-download-folder',
                batch: {origin: location.origin, folder: folder.value, files: files.value},
            });
            status.textContent = result.error || result.status;
        } catch (error) {
            status.textContent = error.message;
        } finally {
            button.disabled = false;
        }
    });
    return true;
})();
