(function() {

/*  function domTheme() {
        return window.document.documentElement.dataset.bsTheme || null;
    }
    
    function storedTheme() {
        return localStorage.getItem("theme");
    }

    function clearStorage() {
        localStorage.removeItem("theme");
        window.document.documentElement.toggleAttribute('data-theme-persisted', false);
    }

    var isToggleable = domTheme() === null;
    var systemTheme = 

    function init() {
        if (!isToggleable) {
            clearStorage();
            return;
        }

        const storedTheme = storedTheme();

        if (storedTheme) {
            this.#apply(storedTheme, { domPersist: true });
        } else {
            this.#apply(this.#systemTheme);
        }
    } */
    
    console.log(Theme.resolvedTheme);
    
    function changeTheme() {
        console.log(window.document.documentElement.dataset.bsTheme);
        
        //chart-cvr
        window.document.querySelector("#chart-cvr > div[data-theme-mode=]").classList.toggle("hidden");
        window.document.querySelector("#chart-cvr > div[data-theme-mode=]").classList.toggle("hidden");
    };
    window.addEventListener("message", (event) => {
        if (event.data && event.data.id && event.data.id === "theme-updated") {
            changeTheme();
        }
    });
})();