/* MediSync AI — Theme Toggle, User Menu & Mobile Navigation Drawer */
(function () {
    'use strict';

    var STORAGE_KEY = 'ms-theme';
    var root = document.documentElement;

    function getStoredTheme() {
        try {
            var stored = window.localStorage.getItem(STORAGE_KEY);
            return stored === 'dark' || stored === 'light' ? stored : null;
        } catch (e) {
            return null;
        }
    }

    function saveTheme(theme) {
        try {
            window.localStorage.setItem(STORAGE_KEY, theme);
        } catch (e) {
            /* Ignore storage errors in private browsing or restricted contexts */
        }
    }

    function getSystemTheme() {
        if (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches) {
            return 'dark';
        }
        return 'light';
    }

    function getCurrentTheme() {
        var attr = root.getAttribute('data-theme');
        if (attr === 'dark' || attr === 'light') {
            return attr;
        }
        return getStoredTheme() || getSystemTheme();
    }

    function applyTheme(theme) {
        root.setAttribute('data-theme', theme);
        var toggle = document.getElementById('ms-theme-toggle');
        if (toggle) {
            var isDark = theme === 'dark';
            toggle.setAttribute('aria-pressed', isDark ? 'true' : 'false');
            toggle.setAttribute('aria-label', isDark ? 'Switch to light mode' : 'Switch to dark mode');
            toggle.setAttribute('title', isDark ? 'Switch to light mode' : 'Switch to dark mode');
        }
    }

    function initThemeToggle() {
        applyTheme(getCurrentTheme());

        var toggle = document.getElementById('ms-theme-toggle');
        if (toggle) {
            toggle.addEventListener('click', function () {
                var next = getCurrentTheme() === 'dark' ? 'light' : 'dark';
                saveTheme(next);
                applyTheme(next);
            });
        }

        if (window.matchMedia) {
            var mq = window.matchMedia('(prefers-color-scheme: dark)');
            var onSystemChange = function (e) {
                if (!getStoredTheme()) {
                    applyTheme(e.matches ? 'dark' : 'light');
                }
            };
            if (typeof mq.addEventListener === 'function') {
                mq.addEventListener('change', onSystemChange);
            } else if (typeof mq.addListener === 'function') {
                mq.addListener(onSystemChange);
            }
        }
    }

    function initUserMenu() {
        var trigger = document.getElementById('ms-user-trigger');
        var dropdown = document.getElementById('ms-user-dropdown');
        if (!trigger || !dropdown) return;

        function setOpen(open) {
            trigger.setAttribute('aria-expanded', open ? 'true' : 'false');
            dropdown.hidden = !open;
        }

        trigger.addEventListener('click', function (e) {
            e.stopPropagation();
            var isOpen = trigger.getAttribute('aria-expanded') === 'true';
            setOpen(!isOpen);
        });

        document.addEventListener('click', function (e) {
            if (!dropdown.hidden && !dropdown.contains(e.target) && !trigger.contains(e.target)) {
                setOpen(false);
            }
        });

        document.addEventListener('keydown', function (e) {
            if (e.key === 'Escape' && !dropdown.hidden) {
                setOpen(false);
                trigger.focus();
            }
        });
    }

    function initMobileDrawer() {
        var toggle = document.getElementById('ms-nav-toggle');
        var drawer = document.getElementById('ms-mobile-drawer');
        var closeBtn = document.getElementById('ms-drawer-close');
        if (!toggle || !drawer) return;

        var FOCUSABLE_SELECTOR =
            'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';

        function getFocusable() {
            return Array.prototype.slice.call(drawer.querySelectorAll(FOCUSABLE_SELECTOR)).filter(function (el) {
                return el.offsetParent !== null;
            });
        }

        function openDrawer() {
            drawer.hidden = false;
            toggle.setAttribute('aria-expanded', 'true');
            toggle.setAttribute('aria-label', 'Close navigation menu');
            document.body.classList.add('ms-drawer-open');
            var focusables = getFocusable();
            if (focusables.length > 0) {
                focusables[0].focus();
            }
        }

        function closeDrawer(returnFocus) {
            if (drawer.hidden) return;
            drawer.hidden = true;
            toggle.setAttribute('aria-expanded', 'false');
            toggle.setAttribute('aria-label', 'Open navigation menu');
            document.body.classList.remove('ms-drawer-open');
            if (returnFocus) {
                toggle.focus();
            }
        }

        toggle.addEventListener('click', function () {
            if (drawer.hidden) {
                openDrawer();
            } else {
                closeDrawer(true);
            }
        });

        if (closeBtn) {
            closeBtn.addEventListener('click', function () {
                closeDrawer(true);
            });
        }

        drawer.addEventListener('click', function (e) {
            if (e.target === drawer) {
                closeDrawer(true);
                return;
            }
            var link = e.target.closest('a');
            if (link) {
                closeDrawer(false);
            }
        });

        document.addEventListener('keydown', function (e) {
            if (drawer.hidden) return;

            if (e.key === 'Escape') {
                e.preventDefault();
                closeDrawer(true);
                return;
            }

            if (e.key === 'Tab') {
                var focusables = getFocusable();
                if (focusables.length === 0) return;
                var first = focusables[0];
                var last = focusables[focusables.length - 1];
                if (e.shiftKey) {
                    if (document.activeElement === first || !drawer.contains(document.activeElement)) {
                        e.preventDefault();
                        last.focus();
                    }
                } else {
                    if (document.activeElement === last || !drawer.contains(document.activeElement)) {
                        e.preventDefault();
                        first.focus();
                    }
                }
            }
        });

        window.addEventListener('resize', function () {
            if (window.innerWidth > 860 && !drawer.hidden) {
                closeDrawer(false);
            }
        });
    }

    document.addEventListener('DOMContentLoaded', function () {
        initThemeToggle();
        initUserMenu();
        initMobileDrawer();
    });
})();
