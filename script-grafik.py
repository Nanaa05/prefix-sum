import matplotlib.pyplot as plt

N = [1000, 100000, 1000000, 100000000]
T_serial = [0.001, 0.084, 0.836, 90.476]
T_gpu = [0.018, 0.135, 0.572, 44.641]
Speedup = [0.053, 0.624, 1.462, 2.027]

plt.figure(figsize=(12, 5))

# Grafik 1: Waktu Komputasi
plt.subplot(1, 2, 1)
plt.plot(N, T_serial, marker='o', label='Serial (CPU)')
plt.plot(N, T_gpu, marker='s', label='Paralel (Total GPU)')
plt.xscale('log')
plt.yscale('log')
plt.xlabel('Ukuran N (log scale)')
plt.ylabel('Waktu Eksekusi (ms) (log scale)')
plt.title('N vs Waktu Komputasi')
plt.legend()
plt.grid(True, which="both", ls="--", alpha=0.5)

# Grafik 2: Speedup
plt.subplot(1, 2, 2)
plt.plot(N, Speedup, marker='^', color='green', label='Speedup')
plt.axhline(y=1, color='r', linestyle='--', label='Titik Impas (Speedup=1)')
plt.xscale('log')
plt.xlabel('Ukuran N (log scale)')
plt.ylabel('Speedup (T_serial / T_total)')
plt.title('N vs Speedup')
plt.legend()
plt.grid(True, which="both", ls="--", alpha=0.5)

plt.tight_layout()
plt.savefig('grafik_reduksi.png')
plt.show()
