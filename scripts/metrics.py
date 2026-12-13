import numpy as np
def si_sdr(est, ref, eps=1e-9):
    n = min(len(est), len(ref)); est = est[:n] - np.mean(est[:n]); ref = ref[:n] - np.mean(ref[:n])
    a = np.dot(est, ref) / (np.dot(ref, ref) + eps); t = a * ref; e = est - t
    return 10 * np.log10((np.dot(t, t) + eps) / (np.dot(e, e) + eps))

def align(est, ref, max_lag=1600):
    """Find the integer lag (<= max_lag samples, i.e. 100 ms at 16 kHz) that best aligns est to ref (est delayed by lag)
    and return the shifted estimate and the lag. Used so a model's fixed processing delay is not counted as distortion."""
    n = min(len(est), len(ref)); e, r = est[:n], ref[:n]
    X = np.fft.rfft(r, 2 * n); Y = np.fft.rfft(e, 2 * n); c = np.fft.irfft(Y * np.conj(X)); c = np.concatenate([c[-n:], c[:n]])
    lags = np.arange(-n, n); m = np.abs(lags) <= max_lag; lag = int(lags[m][np.argmax(np.abs(c[m]))])  # abs: some models flip polarity (SI-SDR is sign-invariant)
    if lag > 0: e = np.concatenate([e[lag:], np.zeros(lag, e.dtype)])
    elif lag < 0: e = np.concatenate([np.zeros(-lag, e.dtype), e[:lag]])
    return e, lag
