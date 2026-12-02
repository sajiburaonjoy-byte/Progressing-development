#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
#include <complex>
using std::vector;
static const int NF = 1024, HOP = 256, NB = 513;

struct Fft {
    vector<std::complex<double>> tw; vector<int> rev;
    Fft() : tw(NF / 2), rev(NF) {
        for (int i = 0; i < NF / 2; i++) tw[i] = std::polar(1.0, -2.0 * M_PI * i / NF);
        int lg = 0; while ((1 << lg) < NF) lg++;
        for (int i = 0; i < NF; i++) { int r = 0; for (int b = 0; b < lg; b++) if (i >> b & 1) r |= 1 << (lg - 1 - b); rev[i] = r; }
    }
    void run(vector<std::complex<double>>& a) const {
        for (int i = 0; i < NF; i++) if (i < rev[i]) std::swap(a[i], a[rev[i]]);
        for (int len = 2; len <= NF; len <<= 1) {
            int half = len / 2, step = NF / len;
            for (int i = 0; i < NF; i += len)
                for (int j = 0; j < half; j++) {
                    std::complex<double> u = a[i + j], v = a[i + j + half] * tw[j * step];
                    a[i + j] = u + v; a[i + j + half] = u - v;
                }
        }
    }
};

struct Stream {
    int nm; vector<double> fb, win; vector<int> lo, hi; Fft fft;
    vector<double> buf; size_t pos = 0; long consumed = 0; bool started = false; vector<std::complex<double>> a;
    Stream(int nm_, const double* fb_, const double* win_) : nm(nm_), fb(fb_, fb_ + (size_t)nm_ * NB), win(win_, win_ + NF), lo(nm_), hi(nm_), a(NF) {
        for (int m = 0; m < nm; m++) {
            int l = NB, h = 0;
            for (int k = 0; k < NB; k++) if (fb[(size_t)m * NB + k] != 0.0) { if (k < l) l = k; h = k + 1; }
            lo[m] = l; hi[m] = h > l ? h : l;
        }
    }
    void frame(const double* x, float* out) {
        for (int i = 0; i < NF; i++) a[i] = std::complex<double>(x[i] * win[i], 0.0);
        fft.run(a);
        double mag[NB];
        for (int k = 0; k < NB; k++) mag[k] = std::abs(a[k]);
        for (int m = 0; m < nm; m++) {
            double s = 0; const double* f = &fb[(size_t)m * NB];
            for (int k = lo[m]; k < hi[m]; k++) s += mag[k] * f[k];
            out[m] = (float)std::log(s > 1e-5 ? s : 1e-5);
        }
    }
    int emit(float* out, int maxf) {
        int n = 0;
        while (n < maxf && buf.size() - pos >= (size_t)NF) {
            frame(buf.data() + pos, out + (size_t)n * nm); n++;
            pos += HOP; consumed += HOP;
        }
        if (pos > 65536) { buf.erase(buf.begin(), buf.begin() + pos); pos = 0; }
        return n;
    }
};

extern "C" {
void* vl_stream_new(int nm, const double* fb, const double* win) { return new Stream(nm, fb, win); }
void vl_stream_free(void* h) { delete (Stream*)h; }

int vl_stream_push(void* h, const int16_t* pcm, int n, float* out, int maxf) {
    Stream* s = (Stream*)h;
    for (int i = 0; i < n; i++) s->buf.push_back(pcm[i] / 32768.0);
    if (!s->started) {
        if ((int)(s->buf.size() - s->pos) < NF / 2 + 1) return 0;
        vector<double> pad(NF / 2);
        for (int i = 0; i < NF / 2; i++) pad[i] = s->buf[NF / 2 - i];
        s->buf.insert(s->buf.begin(), pad.begin(), pad.end()); s->started = true;
    }
    return s->emit(out, maxf);
}

int vl_stream_flush(void* h, float* out, int maxf) {
    Stream* s = (Stream*)h; if (!s->started) return 0;
    s->buf.erase(s->buf.begin(), s->buf.begin() + s->pos); s->pos = 0; int m = (int)s->buf.size(); vector<double> tail(NF / 2);
    for (int i = 0; i < NF / 2; i++) tail[i] = s->buf[m - 2 - i];
    s->buf.insert(s->buf.end(), tail.begin(), tail.end());
    return s->emit(out, maxf);
}

int vl_read_wav16(const char* path, int16_t* out, int maxn, int* sr) {
    FILE* f = fopen(path, "rb"); if (!f) return -1;
    char id[4]; uint32_t sz; if (fread(id, 1, 4, f) != 4 || memcmp(id, "RIFF", 4)) { fclose(f); return -2; }
    fseek(f, 12, SEEK_SET); int ch = 1, bits = 16; *sr = 0;
    while (fread(id, 1, 4, f) == 4 && fread(&sz, 4, 1, f) == 1) {
        if (!memcmp(id, "fmt ", 4)) {
            uint16_t fmt, c, b; uint32_t r; fread(&fmt, 2, 1, f); fread(&c, 2, 1, f); fread(&r, 4, 1, f); fseek(f, 6, SEEK_CUR); fread(&b, 2, 1, f);
            ch = c; bits = b; *sr = (int)r; fseek(f, sz - 16 + (sz & 1), SEEK_CUR);
            if (fmt != 1 || bits != 16) { fclose(f); return -3; }
        } else if (!memcmp(id, "data", 4)) {
            long n = sz / (2 * ch); if (n > maxn) n = maxn;
            if (ch == 1) { n = (long)fread(out, 2, n, f); }
            else { vector<int16_t> t(n * ch); fread(t.data(), 2, n * ch, f); for (long i = 0; i < n; i++) { int s = 0; for (int c = 0; c < ch; c++) s += t[i * ch + c]; out[i] = (int16_t)(s / ch); } }
            fclose(f); return (int)n;
        } else fseek(f, sz + (sz & 1), SEEK_CUR);
    }
    fclose(f); return -4;
}

int vl_write_wav16(const char* path, const int16_t* pcm, int n, int sr) {
    FILE* f = fopen(path, "wb"); if (!f) return -1;
    uint32_t data = (uint32_t)n * 2, riff = 36 + data, fmtsz = 16, rate = (uint32_t)sr, br = rate * 2; uint16_t pcmfmt = 1, ch = 1, ba = 2, bits = 16;
    fwrite("RIFF", 1, 4, f); fwrite(&riff, 4, 1, f); fwrite("WAVEfmt ", 1, 8, f); fwrite(&fmtsz, 4, 1, f); fwrite(&pcmfmt, 2, 1, f); fwrite(&ch, 2, 1, f);
    fwrite(&rate, 4, 1, f); fwrite(&br, 4, 1, f); fwrite(&ba, 2, 1, f); fwrite(&bits, 2, 1, f); fwrite("data", 1, 4, f); fwrite(&data, 4, 1, f);
    fwrite(pcm, 2, n, f); fclose(f); return n;
}
}
