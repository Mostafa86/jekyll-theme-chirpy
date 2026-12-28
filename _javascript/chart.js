'use strict';

(function() {

    function changeTheme() {
        
        // chart-cvr
        window.document.querySelectorAll('#chart-cvr > div[data-theme-mode]').forEach(function (node) {
            node.classList.toggle('hidden');
        });

        // chart-rpc
        window.document.querySelectorAll('#chart-rpc > div[data-theme-mode]').forEach(function (node) {
            node.classList.toggle('hidden');
        });

    };

    function init() {
        var theme = window.document.documentElement.dataset.bsTheme;
        window.addEventListener('DOMContentLoaded', (event) => {
            var cvr = window.document.querySelector(`#chart-cvr > div[data-theme-mode=${theme}]`);
            var rpc = window.document.querySelector(`#chart-rpc > div[data-theme-mode=${theme}]`);
            if (cvr !== null && rpc !== null) {
                // cvr
                cvr.classList.toggle('hidden');

                // rpc
                rpc.classList.toggle('hidden');
            };
        });
    };
    
    // Listen to messages from Theme class
    window.addEventListener('message', (event) => {
        if (event.data && event.data.id && event.data.id === 'theme-updated') {
            changeTheme();
        }
    });

    init();
})();
