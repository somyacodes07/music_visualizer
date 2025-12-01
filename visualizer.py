import sounddevice as sd
import soundfile as sf
import numpy as np
import pygame
import os
import math
import random
from scipy.fftpack import fft

# basic settings
INITIAL_WIDTH = 1200
INITIAL_HEIGHT = 800
FPS = 60

# colors define
COLOR_BG = (5, 5, 10)
COLOR_TEXT = (255, 255, 255)
COLOR_TEXT_DIM = (100, 100, 100)
COLOR_ACCENT = (0, 255, 200)

CHUNK = 2048


class MusicVisualizer:
    def __init__(self):
        pygame.init()
        self.width = INITIAL_WIDTH
        self.height = INITIAL_HEIGHT
        self.screen = pygame.display.set_mode((self.width, self.height), pygame.RESIZABLE)
        pygame.display.set_caption("SS Music Visualizer")
        self.clock = pygame.time.Clock()

        # fonts
        self.font = pygame.font.SysFont("Segoe UI", 16)
        self.font_title = pygame.font.SysFont("Segoe UI", 24, bold=True)
        self.font_time = pygame.font.SysFont("Consolas", 14)
        self.font_hud = pygame.font.SysFont("Arial", 40, bold=True)

        # audio using SOUNDDEVICE
        self.stream = None
        self.data_buffer = np.zeros(CHUNK)
        self.is_playing = False
        self.current_song_index = -1

        # song info
        self.file = None
        self.samplerate = 44100
        self.total_frames = 0
        self.current_frame_pos = 0

        # UI settings
        self.sensitivity = 110
        self.viz_mode = 0
        self.hud_timer = 0
        self.hud_text = ""
        self.is_dragging_seek = False

        # songs
        self.songs_dir = "songs"
        self.playlist = self.load_songs()

        # visualizer
        self.num_bars = 90
        self.bar_heights = np.zeros(self.num_bars)
        self.window = np.hanning(CHUNK)

        # particles
        self.particles = []
        self.hue_offset = 0
        self.glow_surface = pygame.Surface((self.width, self.height), pygame.SRCALPHA)


    def load_songs(self):
        if not os.path.exists(self.songs_dir):
            os.makedirs(self.songs_dir)
            return []
        return sorted([f for f in os.listdir(self.songs_dir) if f.endswith(".wav")])

    def clean_name(self, filename):
        return os.path.splitext(filename)[0].replace("_", " ").replace("-", " ").title()

    def show_hud(self, text):
        self.hud_text = text
        self.hud_timer = 60

    def audio_callback(self, outdata, frames, time, status):
        """Sounddevice will call this every chunk."""
        if not self.is_playing or self.file is None:
            outdata[:] = np.zeros((frames, 1))
            return

        data = self.file.read(frames)
        if len(data) == 0:
            self.file.seek(0)
            data = self.file.read(frames)
            self.current_frame_pos = 0

        if data.ndim > 1:
            data = data.mean(axis=1)  # convert stereo → mono

        # store for FFT
        self.data_buffer = data[:CHUNK]

        outdata[:len(data), 0] = data
        if len(data) < frames:
            outdata[len(data):, 0] = 0

        self.current_frame_pos += frames

    def play_song(self, index):
        if index < 0 or index >= len(self.playlist):
            return

        if self.stream:
            self.stream.stop()
            self.stream.close()

        path = os.path.join(self.songs_dir, self.playlist[index])
        try:
            self.file = sf.SoundFile(path)
        except:
            return

        self.samplerate = self.file.samplerate
        self.total_frames = len(self.file)
        self.current_frame_pos = 0

        self.stream = sd.OutputStream(
            samplerate=self.samplerate,
            channels=1,
            callback=self.audio_callback,
            blocksize=CHUNK,
        )
        self.stream.start()

        self.current_song_index = index
        self.is_playing = True

    def seek_to(self, x_pos):
        if not self.file or self.total_frames == 0:
            return

        bar_x = 20
        bar_width = 210

        rel_x = x_pos - bar_x
        pct = max(0.0, min(1.0, rel_x / bar_width))

        target_frame = int(pct * self.total_frames)

        self.file.seek(target_frame)
        self.current_frame_pos = target_frame

    def format_time(self, seconds):
        m = int(seconds // 60)
        s = int(seconds % 60)
        return f"{m:02}:{s:02}"



    def draw_neon_rect(self, surf, color, rect, border_radius=0):
        glow_color = (color.r, color.g, color.b, 50)
        pygame.draw.rect(surf, glow_color, rect, border_radius=border_radius)

        core_color = (
            min(255, color.r + 100),
            min(255, color.g + 100),
            min(255, color.b + 100),
            255,
        )
        core_rect = (rect[0] + 1, rect[1] + 1, max(1, rect[2] - 2), max(1, rect[3] - 2))
        pygame.draw.rect(surf, core_color, core_rect, border_radius=border_radius)

    def draw_neon_line(self, surf, color, start, end, width):
        glow_color = (color.r, color.g, color.b, 60)
        pygame.draw.line(surf, glow_color, start, end, width + 4)
        core_color = (
            min(255, color.r + 80),
            min(255, color.g + 80),
            min(255, color.b + 80),
            255,
        )
        pygame.draw.line(surf, core_color, start, end, width)

    def get_rainbow_color(self, i, total):
        hue = (self.hue_offset + (i / total) * 180) % 360
        c = pygame.Color(0)
        c.hsla = (hue, 100, 50, 100)
        return c

    def draw_particles(self, cx, cy, beat):
        if beat > 50:
            for _ in range(3):
                angle = random.uniform(0, 6.28)
                speed = random.uniform(2, 8)
                col = self.get_rainbow_color(random.randint(0, 100), 100)
                self.particles.append({
                    "x": cx, "y": cy,
                    "dx": math.cos(angle) * speed,
                    "dy": math.sin(angle) * speed,
                    "life": 255,
                    "color": col,
                    "size": random.randint(2, 5),
                })

        for p in self.particles[:]:
            p["x"] += p["dx"]
            p["y"] += p["dy"]
            p["life"] -= 4

            if p["life"] <= 0:
                self.particles.remove(p)
                continue

            pygame.draw.circle(
                self.glow_surface,
                (p["color"].r, p["color"].g, p["color"].b, max(0, p["life"] // 4)),
                (int(p["x"]), int(p["y"])),
                p["size"] * 2,
            )

    def draw_visualizer(self):
        raw_data = self.data_buffer

        self.glow_surface.fill((0, 0, 0, 0))
        self.hue_offset = (self.hue_offset + 0.5) % 360

        # FFT
        if len(raw_data) < CHUNK:
            return

        windowed = raw_data * self.window
        fft_complex = fft(windowed)
        fft_mag = np.abs(fft_complex)[:CHUNK // 2]
        fft_mag = np.log10(fft_mag + 1)

        step = len(fft_mag) // self.num_bars
        target = []
        for i in range(self.num_bars):
            val = np.mean(fft_mag[i * step:(i + 1) * step])
            target.append(val * self.sensitivity)

        bass = np.mean(target[:10])

        viz_width = self.width - 250
        cx = 250 + (viz_width // 2)
        cy = self.height // 2

        if bass > 60:
            cx += random.randint(-3, 3)
            cy += random.randint(-3, 3)

        self.draw_particles(cx, cy, bass)

 
        if self.viz_mode == 0:
            half = self.num_bars // 2
            bar_w = max(2, (viz_width // (half * 2)) - 2)

            for i in range(half):
                idx = i * 2
                if idx >= len(target):
                    break

                self.bar_heights[i] += (target[idx] - self.bar_heights[i]) * 0.2
                h = min(self.bar_heights[i], self.height // 2 - 20)

                col = self.get_rainbow_color(i, half)

                xr = cx + 5 + i * (bar_w + 2)
                rect_r = (xr, cy - h, bar_w, h)
                self.draw_neon_rect(self.glow_surface, col, rect_r, 3)

                xl = cx - 5 - (i + 1) * (bar_w + 2)
                rect_l = (xl, cy - h, bar_w, h)
                self.draw_neon_rect(self.glow_surface, col, rect_l, 3)

   
        else:
            radius = 100 + (5 if bass > 40 else 0)

            orb_color = self.get_rainbow_color(0, 10)
            pygame.draw.circle(self.glow_surface, (orb_color.r, orb_color.g, orb_color.b, 50), (cx, cy), radius)

            circle_data = list(reversed(target)) + target
            total = len(circle_data)

            for i in range(total):
                val = circle_data[i]
                h = min(val * 0.8, 300)
                angle = (i / total) * 2 * math.pi - (math.pi / 2)

                sx = cx + radius * math.cos(angle)
                sy = cy + radius * math.sin(angle)
                ex = cx + (radius + h) * math.cos(angle)
                ey = cy + (radius + h) * math.sin(angle)

                col = self.get_rainbow_color(i, total)
                self.draw_neon_line(self.glow_surface, col, (sx, sy), (ex, ey), 4)

        self.screen.blit(self.glow_surface, (0, 0))

 

    def draw_ui(self):
        pygame.draw.rect(self.screen, (20, 20, 25), (0, 0, 250, self.height))
        pygame.draw.line(self.screen, (50, 50, 60), (250, 0), (250, self.height))

        # progress bar
        if self.file and self.total_frames > 0:
            if self.is_dragging_seek:
                mx = pygame.mouse.get_pos()[0]
                pct = max(0.0, min(1.0, (mx - 20) / 210))
            else:
                pct = self.current_frame_pos / self.total_frames

            cur_sec = (pct * self.total_frames) / self.samplerate
            tot_sec = self.total_frames / self.samplerate

            t = f"{self.format_time(cur_sec)} / {self.format_time(tot_sec)}"
            self.screen.blit(self.font_time.render(t, True, COLOR_ACCENT), (20, self.height - 60))

            # bar
            pygame.draw.rect(self.screen, (50, 50, 50), (20, self.height - 35, 210, 8), border_radius=4)
            pygame.draw.rect(self.screen, COLOR_ACCENT, (20, self.height - 35, int(210 * pct), 8), border_radius=4)

        # playlist
        self.screen.blit(self.font_title.render("Sa Re Ga...", True, COLOR_TEXT), (20, 20))
        for i, song in enumerate(self.playlist):
            y = 70 + i * 30
            if y > self.height - 100:
                break

            col = COLOR_ACCENT if i == self.current_song_index else COLOR_TEXT_DIM

            if i == self.current_song_index:
                pygame.draw.rect(self.screen, (30, 60, 60), (10, y - 5, 230, 28), border_radius=5)

            name = self.clean_name(song)[:22]
            self.screen.blit(self.font.render(f"{i + 1}. {name}", True, col), (20, y))

        info = self.font.render("M: Mode | UP/DOWN: Size", True, (80, 80, 100))
        self.screen.blit(info, (20, self.height - 20))

        # HUD
        if self.hud_timer > 0:
            self.hud_timer -= 1
            surf = self.font_hud.render(self.hud_text, True, COLOR_TEXT)
            rect = surf.get_rect(center=(self.width // 2 + 125, self.height // 2))
            bg = pygame.Surface((rect.width + 40, rect.height + 20))
            bg.fill((0, 0, 0))
            bg.set_alpha(150)
            self.screen.blit(bg, (rect.x - 20, rect.y - 10))
            self.screen.blit(surf, rect)

    # -------------------------------
    # MAIN LOOP
    # -------------------------------

    def run(self):
        running = True
        while running:
            self.screen.fill(COLOR_BG)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                if event.type == pygame.VIDEORESIZE:
                    self.width, self.height = event.w, event.h
                    self.screen = pygame.display.set_mode((self.width, self.height), pygame.RESIZABLE)
                    self.glow_surface = pygame.Surface((self.width, self.height), pygame.SRCALPHA)

                if event.type == pygame.MOUSEBUTTONDOWN:
                    mx, my = pygame.mouse.get_pos()

                    # playlist click
                    if mx < 250 and my < self.height - 70:
                        idx = (my - 70) // 30
                        if 0 <= idx < len(self.playlist):
                            self.play_song(idx)

                    # seek bar
                    if 10 < mx < 240 and self.height - 50 < my < self.height - 20:
                        self.is_dragging_seek = True
                        self.seek_to(mx)

                if event.type == pygame.MOUSEBUTTONUP:
                    if self.is_dragging_seek:
                        self.seek_to(pygame.mouse.get_pos()[0])
                        self.is_dragging_seek = False

                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_SPACE:
                        self.is_playing = not self.is_playing
                    if event.key == pygame.K_m:
                        self.viz_mode = 1 - self.viz_mode
                        self.show_hud("GOOLA" if self.viz_mode else "DABBA")
                    if event.key == pygame.K_UP:
                        self.sensitivity += 2
                        self.show_hud(f"SIZE: {self.sensitivity}")
                    if event.key == pygame.K_DOWN:
                        self.sensitivity = max(2, self.sensitivity - 2)
                        self.show_hud(f"SIZE: {self.sensitivity}")
                    if event.key == pygame.K_F11:
                        if self.screen.get_flags() & pygame.FULLSCREEN:
                            pygame.display.set_mode((INITIAL_WIDTH, INITIAL_HEIGHT), pygame.RESIZABLE)
                        else:
                            pygame.display.set_mode((0, 0), pygame.FULLSCREEN)

            self.draw_visualizer()
            self.draw_ui()
            pygame.display.flip()
            self.clock.tick(FPS)

        if self.stream:
            self.stream.stop()
            self.stream.close()

        pygame.quit()


if __name__ == "__main__":
    MusicVisualizer().run()
