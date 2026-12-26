/**
 * Interactive letter -> two bouquet options -> 9:16 cinema player controller
 */

const EXPERIENCES = {
  ascii: {
    id: "ascii",
    src: "assets/red_ascii_bouquet.mp4",
    badge: "CRIMSON ROSE",
    badgeClass: "badge-rose",
    switchLabel: "Other bloom ↻",
    other: "ice",
  },
  ice: {
    id: "ice",
    src: "assets/ice_flower_bouquet.mp4",
    badge: "CRYSTAL BLOOM",
    badgeClass: "badge-ice",
    switchLabel: "Other bloom ↻",
    other: "ascii",
  },
};

const viewLetter = document.getElementById("view-letter");
const viewOptions = document.getElementById("view-options");
const viewPlayer = document.getElementById("view-player");

const envelopeBtn = document.getElementById("envelope-btn");
const btnFold = document.getElementById("btn-fold");
const btnBack = document.getElementById("btn-back");
const btnSwitch = document.getElementById("btn-switch");
const btnPlayPause = document.getElementById("btn-play-pause");
const btnReplay = document.getElementById("btn-replay");
const progressTrack = document.getElementById("progress-track");
const progressFill = document.getElementById("progress-fill");
const timeLabel = document.getElementById("time-label");
const playerBadge = document.getElementById("player-badge");
const videoEl = document.getElementById("bouquet-video");
const videoLoading = document.getElementById("video-loading");

let activeChoice = null;
let isAnimatingLetter = false;

function showView(target) {
  const all = [viewLetter, viewOptions, viewPlayer];
  all.forEach((v) => {
    if (v === target) {
      v.hidden = false;
      requestAnimationFrame(() => v.classList.add("view-active"));
    } else {
      v.classList.remove("view-active");
      setTimeout(() => {
        if (!v.classList.contains("view-active")) v.hidden = true;
      }, 360);
    }
  });
}

// 1. Tap floating envelope -> animate geometric flap + rising card -> reveal options
envelopeBtn.addEventListener("click", () => {
  if (isAnimatingLetter) return;
  isAnimatingLetter = true;
  envelopeBtn.classList.add("is-opening");

  setTimeout(() => {
    showView(viewOptions);
    setTimeout(() => {
      envelopeBtn.classList.remove("is-opening");
      isAnimatingLetter = false;
    }, 500);
  }, 850);
});

// Fold letter back to landing view
btnFold.addEventListener("click", () => {
  clearSelectedCards();
  showView(viewLetter);
});

const choiceCards = Array.from(document.querySelectorAll(".choice-card"));

function clearSelectedCards() {
  choiceCards.forEach((c) => {
    c.classList.remove("is-selected");
    c.setAttribute("aria-expanded", "false");
  });
}

function selectCard(card) {
  const alreadySelected = card.classList.contains("is-selected");
  clearSelectedCards();
  if (!alreadySelected) {
    card.classList.add("is-selected");
    card.setAttribute("aria-expanded", "true");
  }
}

// 2. Choose either bouquet option
function openExperience(choiceKey) {
  const exp = EXPERIENCES[choiceKey];
  if (!exp) return;
  activeChoice = choiceKey;

  playerBadge.textContent = exp.badge;
  playerBadge.className = `card-badge ${exp.badgeClass}`;
  btnSwitch.textContent = exp.switchLabel;

  videoLoading.hidden = false;
  progressFill.style.width = "0%";
  timeLabel.textContent = "0:00 / 0:15";

  videoEl.src = exp.src;
  videoEl.currentTime = 0;
  videoEl.load();

  showView(viewPlayer);

  const playPromise = videoEl.play();
  if (playPromise && typeof playPromise.catch === "function") {
    playPromise.catch(() => {
      btnPlayPause.textContent = "Play";
    });
  }
}

choiceCards.forEach((card) => {
  const key = card.getAttribute("data-choice");
  const openBtn = card.querySelector("[data-open]");

  if (openBtn) {
    openBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      openExperience(key);
    });
  }

  card.addEventListener("click", () => {
    if (card.classList.contains("is-selected")) {
      openExperience(key);
    } else {
      selectCard(card);
    }
  });

  card.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      if (card.classList.contains("is-selected")) {
        openExperience(key);
      } else {
        selectCard(card);
      }
    }
  });
});

// 3. Player Controls
btnBack.addEventListener("click", () => {
  videoEl.pause();
  showView(viewOptions);
});

btnSwitch.addEventListener("click", () => {
  if (!activeChoice) return;
  openExperience(EXPERIENCES[activeChoice].other);
});

btnPlayPause.addEventListener("click", () => {
  if (videoEl.paused) {
    videoEl.play();
  } else {
    videoEl.pause();
  }
});

btnReplay.addEventListener("click", () => {
  videoEl.currentTime = 0;
  videoEl.play();
});

function hideLoader() {
  videoLoading.hidden = true;
}

videoEl.addEventListener("playing", () => {
  hideLoader();
  btnPlayPause.textContent = "Pause";
});

videoEl.addEventListener("canplay", hideLoader);
videoEl.addEventListener("loadeddata", hideLoader);

videoEl.addEventListener("pause", () => {
  btnPlayPause.textContent = "Play";
});

videoEl.addEventListener("waiting", () => {
  if (videoEl.readyState < 3) {
    videoLoading.hidden = false;
  }
});

function fmtTime(sec) {
  if (!Number.isFinite(sec)) return "0:00";
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${s < 10 ? "0" : ""}${s}`;
}

videoEl.addEventListener("timeupdate", () => {
  const dur = videoEl.duration || 15;
  const pct = Math.min(100, (videoEl.currentTime / dur) * 100);
  progressFill.style.width = `${pct}%`;
  timeLabel.textContent = `${fmtTime(videoEl.currentTime)} / ${fmtTime(dur)}`;
});

progressTrack.addEventListener("click", (e) => {
  const rect = progressTrack.getBoundingClientRect();
  const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
  if (videoEl.duration) {
    videoEl.currentTime = ratio * videoEl.duration;
  }
});
