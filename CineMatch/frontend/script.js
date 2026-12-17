const API_URL = "http://localhost:8080/api/recommend";

let searchMode = "description";

const tabs = document.querySelectorAll(".tab");
const searchForm = document.getElementById("searchForm");
const searchInput = document.getElementById("searchInput");
const searchButton = document.getElementById("searchButton");
const searchHint = document.getElementById("searchHint");
const statusBox = document.getElementById("status");
const resultsBox = document.getElementById("results");
const resultCount = document.getElementById("resultCount");

// Switch search mode
tabs.forEach(tab => {

    tab.addEventListener("click", () => {

        tabs.forEach(item => item.classList.remove("active"));

        tab.classList.add("active");

        searchMode = tab.dataset.mode;

        if (searchMode === "description") {

            searchInput.placeholder =
                "Describe a movie you want to watch...";

            searchHint.textContent =
                "Example: space adventure alien planet";

        } else {

            searchInput.placeholder =
                "Enter an existing movie title...";

            searchHint.textContent =
                "Example: Avatar";

        }

    });

});

// Search movies
searchForm.addEventListener("submit", async (event) => {

    event.preventDefault();

    const query = searchInput.value.trim();

    if (!query) {
        return;
    }

    resultsBox.innerHTML = "";
    resultCount.textContent = "0 Movies";

    statusBox.className = "status";
    statusBox.textContent = "Finding recommendations...";

    searchButton.disabled = true;
    searchButton.textContent = "Searching...";

    try {

        const response = await fetch(API_URL, {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                mode: searchMode,
                query: query
            })

        });

        if (!response.ok) {
            throw new Error("Recommendation server returned an error.");
        }

        const data = await response.json();

        displayResults(data.results || []);

    } catch (error) {

        statusBox.className = "status error";

        statusBox.textContent =
            "Cannot connect to the recommendation server. " +
            "The C++ backend API has not been connected yet.";

        console.error(error);

    } finally {

        searchButton.disabled = false;
        searchButton.textContent = "Find Movies";

    }

});

// Display recommendation cards
function displayResults(movies) {

    resultsBox.innerHTML = "";

    if (movies.length === 0) {

        statusBox.className = "status";
        statusBox.textContent = "No recommendations found.";

        resultCount.textContent = "0 Movies";

        return;
    }

    statusBox.textContent = "Recommendations found successfully!";

    resultCount.textContent = movies.length + " Movies";

    movies.forEach((movie, index) => {

        const card = document.createElement("div");

        card.className = "movie-card";

        const number = document.createElement("div");
        number.className = "movie-number";
        number.textContent = "RECOMMENDATION #" + (index + 1);

        const title = document.createElement("h3");
        title.textContent = movie.title;

        const id = document.createElement("p");
        id.className = "movie-id";
        id.textContent = "Movie ID: " + movie.id;

        const label = document.createElement("p");
        label.className = "distance-label";
        label.textContent = "Angular Distance";

        const distance = document.createElement("p");
        distance.className = "distance";
        distance.textContent = Number(movie.distance).toFixed(5);

        card.append(number, title, id, label, distance);

        resultsBox.appendChild(card);

    });

}