'use strict';

const extensionApi = globalThis.browser ?? globalThis.chrome;

function safeName(value, fallback) {
    const cleaned = value.replace(/[<>:"/\\|?*\u0000-\u001f\u007f]/g, '_').trim().slice(0, 120).replace(/[. ]+$/, '');
    return cleaned || fallback;
}

async function queueBatch(result, senderUrl) {
    if (!senderUrl || !/^https?:\/\//.test(senderUrl) || result.origin !== new URL(senderUrl).origin) {
        throw new Error('Open a completed SHARP photo batch first.');
    }
    const files = JSON.parse(result.files);
    if (!Array.isArray(files) || !files.length || !files.every(file =>
        file && /^[a-f0-9]{8}\.(png|ply|mp4|gif)$/.test(file.filename) && typeof file.source_name === 'string')) {
        throw new Error('The SHARP batch has an invalid download list.');
    }

    const date = new Date();
    const day = [date.getFullYear(), date.getMonth() + 1, date.getDate()]
        .map(part => String(part).padStart(2, '0')).join('-');
    const folder = `SharpExtracts/${safeName(result.folder, 'SHARP')} - ${day}`;
    const results = await Promise.allSettled(files.map(file => {
        const extension = file.filename.slice(file.filename.lastIndexOf('.'));
        const source = safeName(file.source_name.replace(/\.[^.]+$/, ''), 'Output');
        return extensionApi.downloads.download({
            url: new URL('/api/files/' + file.filename, result.origin).href,
            filename: `${folder}/${source} - Stereo${extension}`,
            saveAs: false,
            conflictAction: 'uniquify',
        });
    }));
    const queued = results.filter(result => result.status === 'fulfilled').length;
    return `Queued ${queued} of ${files.length} downloads in ${folder}.`;
}

extensionApi.runtime.onMessage.addListener((message, sender, reply) => {
    if (message?.type !== 'sharp-download-folder') return false;
    queueBatch(message.batch, sender.url).then(
        status => reply({status}),
        error => reply({error: error.message})
    );
    return true;
});
