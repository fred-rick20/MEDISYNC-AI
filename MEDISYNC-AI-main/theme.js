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

        function getItems() {
            return Array.prototype.slice.call(dropdown.querySelectorAll('[role="menuitem"]'));
        }

        function setOpen(open, focusIndex) {
            trigger.setAttribute('aria-expanded', open ? 'true' : 'false');
            dropdown.hidden = !open;
            if (open && typeof focusIndex === 'number') {
                var items = getItems();
                if (items.length > 0) {
                    var idx = Math.max(0, Math.min(focusIndex, items.length - 1));
                    items[idx].focus();
                }
            }
        }

        function closeMenu(returnFocus) {
            if (dropdown.hidden) return;
            setOpen(false);
            if (returnFocus) {
                trigger.focus();
            }
        }

        trigger.addEventListener('click', function (e) {
            e.stopPropagation();
            var isOpen = trigger.getAttribute('aria-expanded') === 'true';
            setOpen(!isOpen);
        });

        trigger.addEventListener('keydown', function (e) {
            var isOpen = !dropdown.hidden;
            if (e.key === 'ArrowDown') {
                e.preventDefault();
                setOpen(true, 0);
            } else if (e.key === 'ArrowUp') {
                e.preventDefault();
                var items = getItems();
                setOpen(true, items.length - 1);
            } else if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                if (isOpen) {
                    closeMenu(true);
                } else {
                    setOpen(true, 0);
                }
            } else if (e.key === 'Escape' && isOpen) {
                e.preventDefault();
                closeMenu(true);
            }
        });

        dropdown.addEventListener('keydown', function (e) {
            var items = getItems();
            if (items.length === 0) return;
            var currentIndex = items.indexOf(document.activeElement);

            if (e.key === 'ArrowDown') {
                e.preventDefault();
                var next = currentIndex >= 0 ? (currentIndex + 1) % items.length : 0;
                items[next].focus();
            } else if (e.key === 'ArrowUp') {
                e.preventDefault();
                var prev = currentIndex >= 0 ? (currentIndex - 1 + items.length) % items.length : items.length - 1;
                items[prev].focus();
            } else if (e.key === 'Home') {
                e.preventDefault();
                items[0].focus();
            } else if (e.key === 'End') {
                e.preventDefault();
                items[items.length - 1].focus();
            } else if (e.key === 'Escape') {
                e.preventDefault();
                closeMenu(true);
            } else if (e.key === 'Tab') {
                closeMenu(false);
            }
        });

        document.addEventListener('click', function (e) {
            if (!dropdown.hidden && !dropdown.contains(e.target) && !trigger.contains(e.target)) {
                closeMenu(false);
            }
        });

        document.addEventListener('keydown', function (e) {
            if (e.key === 'Escape' && !dropdown.hidden) {
                e.preventDefault();
                closeMenu(true);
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

    function initFeedbackModal() {
        var trigger = document.getElementById('feedbackBtn');
        var modal = document.getElementById('feedbackModal');
        var closeBtn = document.getElementById('feedbackModalClose');
        var cancelBtn = document.getElementById('feedbackCancel');
        var form = document.getElementById('feedbackForm');
        var input = document.getElementById('feedbackInput');
        var successAlert = document.getElementById('feedbackSuccess');
        if (!trigger || !modal) return;

        var FOCUSABLE_SELECTOR =
            'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';

        function getFocusable() {
            return Array.prototype.slice.call(modal.querySelectorAll(FOCUSABLE_SELECTOR)).filter(function (el) {
                return el.offsetParent !== null;
            });
        }

        var submitBtn = form ? form.querySelector('button[type="submit"]') : null;
        var errorAlert = document.getElementById('feedbackError');
        if (!errorAlert && successAlert && successAlert.parentNode) {
            errorAlert = document.createElement('div');
            errorAlert.id = 'feedbackError';
            errorAlert.className = 'ms-alert ms-alert--error';
            errorAlert.setAttribute('role', 'alert');
            errorAlert.hidden = true;
            var errText = document.createElement('div');
            errorAlert.appendChild(errText);
            successAlert.parentNode.insertBefore(errorAlert, successAlert.nextSibling);
        }

        function showFeedbackError(msg) {
            if (!errorAlert) return;
            var textBox = errorAlert.firstElementChild || errorAlert;
            textBox.textContent = msg;
            errorAlert.hidden = false;
        }

        function hideFeedbackError() {
            if (!errorAlert) return;
            var textBox = errorAlert.firstElementChild || errorAlert;
            textBox.textContent = '';
            errorAlert.hidden = true;
        }

        function openModal() {
            modal.hidden = false;
            document.body.classList.add('ms-modal-open');
            if (successAlert) successAlert.hidden = true;
            hideFeedbackError();
            if (input) {
                input.focus();
            } else {
                var focusables = getFocusable();
                if (focusables.length > 0) focusables[0].focus();
            }
        }

        function closeModal() {
            if (modal.hidden) return;
            modal.hidden = true;
            document.body.classList.remove('ms-modal-open');
            trigger.focus();
        }

        trigger.addEventListener('click', openModal);
        if (closeBtn) closeBtn.addEventListener('click', closeModal);
        if (cancelBtn) cancelBtn.addEventListener('click', closeModal);

        modal.addEventListener('click', function (e) {
            if (e.target === modal) {
                closeModal();
            }
        });

        document.addEventListener('keydown', function (e) {
            if (modal.hidden) return;

            if (e.key === 'Escape') {
                e.preventDefault();
                closeModal();
                return;
            }

            if (e.key === 'Tab') {
                var focusables = getFocusable();
                if (focusables.length === 0) return;
                var first = focusables[0];
                var last = focusables[focusables.length - 1];
                if (e.shiftKey) {
                    if (document.activeElement === first || !modal.contains(document.activeElement)) {
                        e.preventDefault();
                        last.focus();
                    }
                } else {
                    if (document.activeElement === last || !modal.contains(document.activeElement)) {
                        e.preventDefault();
                        first.focus();
                    }
                }
            }
        });

        if (form) {
            form.addEventListener('submit', async function (e) {
                e.preventDefault();
                if (successAlert) successAlert.hidden = true;
                hideFeedbackError();

                var text = input ? input.value.trim() : '';
                if (!text) {
                    showFeedbackError('Please enter your feedback before submitting.');
                    if (input) input.focus();
                    return;
                }
                if (text.length > 2000) {
                    showFeedbackError('Feedback must be 2000 characters or fewer.');
                    if (input) input.focus();
                    return;
                }

                if (submitBtn) {
                    submitBtn.disabled = true;
                    submitBtn.setAttribute('aria-busy', 'true');
                }

                try {
                    var response = await fetch('/feedback', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ feedback: text })
                    });

                    if (response.ok && !response.redirected) {
                        form.reset();
                        if (successAlert) {
                            successAlert.hidden = false;
                        }
                        if (closeBtn) {
                            closeBtn.focus();
                        }
                    } else {
                        var errMsg = 'Could not send your feedback right now. Please try again.';
                        if (response.redirected) {
                            errMsg = 'Please log in to submit feedback.';
                        } else {
                            try {
                                var data = await response.json();
                                if (data && typeof data.error === 'string' && data.error.trim()) {
                                    errMsg = data.error.trim();
                                }
                            } catch (parseErr) {}
                        }
                        showFeedbackError(errMsg);
                        if (input) input.focus();
                    }
                } catch (err) {
                    showFeedbackError('Could not send your feedback right now. Please try again.');
                    if (input) input.focus();
                } finally {
                    if (submitBtn) {
                        submitBtn.disabled = false;
                        submitBtn.setAttribute('aria-busy', 'false');
                    }
                }
            });
        }
    }

    document.addEventListener('DOMContentLoaded', function () {
        initThemeToggle();
        initUserMenu();
        initMobileDrawer();
        initFeedbackModal();
    });
})();
