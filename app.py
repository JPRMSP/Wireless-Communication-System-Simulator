import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

# ---------------- Streamlit UI ----------------
st.title("📡 Wireless Communication System Simulator")
st.markdown("### Real-Time Modeling & Simulation of Wireless Systems")

# User controls
mod_scheme = st.selectbox("Select Modulation Scheme", ["BPSK", "QPSK", "16-QAM"])
channel_type = st.selectbox("Select Channel Model", ["AWGN", "Rayleigh Fading"])
snr_db = st.slider("SNR (dB)", 0, 30, 10)
num_symbols = st.slider("Number of Symbols", 100, 5000, 1000)

# ---------------- Simulation Functions ----------------
def generate_bits(num_bits):
    return np.random.randint(0, 2, num_bits)

def modulate(bits, scheme):
    if scheme == "BPSK":
        return 2*bits - 1
    elif scheme == "QPSK":
        bits = bits.reshape((-1, 2))
        return (2*bits[:,0]-1) + 1j*(2*bits[:,1]-1)
    elif scheme == "16-QAM":
        bits = bits.reshape((-1, 4))
        mapping = 2*bits[:,:2].dot([2,1]) - 3
        mapping_i = mapping
        mapping = 2*bits[:,2:].dot([2,1]) - 3
        mapping_q = mapping
        return mapping_i + 1j*mapping_q

def add_channel_noise(symbols, snr_db, channel):
    snr_linear = 10**(snr_db/10)
    power = np.mean(np.abs(symbols)**2)
    noise_power = power/snr_linear
    noise = np.sqrt(noise_power/2) * (np.random.randn(len(symbols)) + 1j*np.random.randn(len(symbols)))
    
    if channel == "AWGN":
        return symbols + noise
    elif channel == "Rayleigh Fading":
        h = (np.random.randn(len(symbols)) + 1j*np.random.randn(len(symbols)))/np.sqrt(2)
        return h*symbols + noise, h
    return symbols + noise

def detect(received, scheme, h=None):
    if h is not None:
        received = received/h  # Equalization
    
    if scheme == "BPSK":
        return (received.real > 0).astype(int)
    elif scheme == "QPSK":
        return np.column_stack([(received.real > 0).astype(int),
                                (received.imag > 0).astype(int)]).reshape(-1)
    elif scheme == "16-QAM":
        I = np.round((received.real+3)/2).clip(0,3).astype(int)
        Q = np.round((received.imag+3)/2).clip(0,3).astype(int)
        bits = np.column_stack([I//2, I%2, Q//2, Q%2]).reshape(-1)
        return bits

def calculate_ber(tx_bits, rx_bits):
    return np.mean(tx_bits != rx_bits)

# ---------------- Run Simulation ----------------
bits_per_symbol = {"BPSK":1, "QPSK":2, "16-QAM":4}[mod_scheme]
tx_bits = generate_bits(num_symbols*bits_per_symbol)
symbols = modulate(tx_bits, mod_scheme)

if channel_type == "Rayleigh Fading":
    rx_symbols, h = add_channel_noise(symbols, snr_db, channel_type)
    rx_bits = detect(rx_symbols, mod_scheme, h)
else:
    rx_symbols = add_channel_noise(symbols, snr_db, channel_type)
    rx_bits = detect(rx_symbols, mod_scheme)

ber = calculate_ber(tx_bits, rx_bits)

# ---------------- Display Results ----------------
st.subheader("Simulation Results")
st.write(f"**Bit Error Rate (BER):** {ber:.5f}")

# Constellation Plot
fig, ax = plt.subplots()
ax.scatter(rx_symbols.real[:500], rx_symbols.imag[:500], s=10, alpha=0.6, label="Received Symbols")
ax.set_title("Constellation Diagram")
ax.set_xlabel("In-phase")
ax.set_ylabel("Quadrature")
ax.grid(True)
st.pyplot(fig)

# BER vs SNR curve (extra simulation)
snr_range = np.arange(0, 21, 2)
ber_values = []
for snr in snr_range:
    if channel_type == "Rayleigh Fading":
        rx_symbols, h = add_channel_noise(symbols, snr, channel_type)
        rx_bits = detect(rx_symbols, mod_scheme, h)
    else:
        rx_symbols = add_channel_noise(symbols, snr, channel_type)
        rx_bits = detect(rx_symbols, mod_scheme)
    ber_values.append(calculate_ber(tx_bits, rx_bits))

fig2, ax2 = plt.subplots()
ax2.semilogy(snr_range, ber_values, marker="o")
ax2.set_title("BER vs SNR")
ax2.set_xlabel("SNR (dB)")
ax2.set_ylabel("BER (log scale)")
ax2.grid(True, which="both")
st.pyplot(fig2)
