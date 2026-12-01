"""Restore a server-validated login across reloads in the same browser tab."""

import streamlit as st


SESSION_BRIDGE = """
    export default function ({data, setStateValue}) {
        const key = 'tfc.cloud.login';
        let token = '';
        try {
            if (data.clear) sessionStorage.removeItem(key);
            if (data.write) sessionStorage.setItem(key, data.write);
            token = sessionStorage.getItem(key) || '';
        } catch {
            // Browsers without storage can still use their current connection.
        }
        setStateValue('token', token);
    }
"""


def login_session(**kwargs):
    return st.components.v2.component('tfc_tab_login', js=SESSION_BRIDGE)(**kwargs)
