#include <iostream>
#include <fstream>
#include <sstream>
#include <map>
#include <algorithm>
#include <set>
#include <string>
#include <cmath>
#include <vector>
#include <memory>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <limits>

#include <unicode/unistr.h>
#include <unicode/normalizer2.h>
#include <unicode/brkiter.h>
#include <unicode/locid.h>
#include <unicode/ubrk.h>
#include <unicode/utypes.h>

#include "init.h"
#include "space.h"
#include "space/space_scalar.h"
#include "index.h"
#include "params.h"
#include "knnquery.h"
#include "knnqueue.h"
#include "methodfactory.h"
#include "spacefactory.h"

using namespace std;
using namespace similarity;

namespace fs = std::filesystem;
using Clock = chrono::steady_clock;

// -------------------- Movie project configuration --------------------

const string MOVIES_FILE =
    "Miniproject/data/processed/movies.tsv";

const string SAVE_DIR = "saved_movie";

const string METADATA_FILE =
    "saved_movie/metadata.bin";

const string VECTORS_FILE =
    "saved_movie/vectors.bin";

const string INDEX_FILE =
    "saved_movie/index/hnsw_index.bin";

const string MAGIC = "MOVIETFIDF1";

// -------------------- Binary file helpers --------------------

template <typename T>
void writeValue(ofstream& out, const T& value)
{
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));

    if (!out)
        throw runtime_error("Failed writing binary file.");
}

template <typename T>
void readValue(ifstream& in, T& value)
{
    in.read(reinterpret_cast<char*>(&value), sizeof(T));

    if (!in)
        throw runtime_error("Unexpected end or read error in binary file.");
}

void writeString(ofstream& out, const string& value)
{
    uint64_t length = static_cast<uint64_t>(value.size());

    writeValue(out, length);

    out.write(value.data(), static_cast<streamsize>(length));

    if (!out)
        throw runtime_error("Failed writing string to binary file.");
}

string readString(ifstream& in)
{
    uint64_t length = 0;

    readValue(in, length);

    if (length > 10000000ULL)
        throw runtime_error("Invalid string length in metadata file.");

    string value(static_cast<size_t>(length), '\0');

    in.read(value.data(), static_cast<streamsize>(length));

    if (!in)
        throw runtime_error("Failed reading string from metadata file.");

    return value;
}

// -------------------- ICU4C Unicode tokenization --------------------

vector<string> words(const string& input)
{
    vector<string> tokens;

    icu::UnicodeString text =
        icu::UnicodeString::fromUTF8(input);

    UErrorCode status = U_ZERO_ERROR;

    const icu::Normalizer2* normalizer =
        icu::Normalizer2::getNFCInstance(status);

    if (U_FAILURE(status) || normalizer == nullptr)
        throw runtime_error("ICU NFC normalizer initialization failed.");

    text.toLower(icu::Locale::getRoot());

    icu::UnicodeString normalized;

    normalizer->normalize(text, normalized, status);

    if (U_FAILURE(status))
        throw runtime_error("ICU Unicode normalization failed.");

    status = U_ZERO_ERROR;

    unique_ptr<icu::BreakIterator> iterator(
        icu::BreakIterator::createWordInstance(
            icu::Locale::getRoot(), status));

    if (U_FAILURE(status) || iterator == nullptr)
        throw runtime_error("ICU word-break iterator initialization failed.");

    iterator->setText(normalized);

    int32_t start = iterator->first();

    for (int32_t end = iterator->next();
         end != icu::BreakIterator::DONE;
         start = end, end = iterator->next())
    {
        if (iterator->getRuleStatus() >= UBRK_WORD_NONE_LIMIT)
        {
            icu::UnicodeString token =
                normalized.tempSubStringBetween(start, end);

            string utf8Token;

            token.toUTF8String(utf8Token);

            tokens.push_back(utf8Token);
        }
    }

    return tokens;
}

// -------------------- TF-IDF --------------------

vector<float> makeTFIDFFromTokens(
    const vector<string>& tokens,
    const map<string, int>& pos,
    const map<string, double>& idf,
    size_t dimension)
{
    vector<float> v(dimension, 0.0f);

    map<string, int> tf;

    for (const string& word : tokens)
    {
        if (pos.find(word) != pos.end())
            tf[word]++;
    }

    for (const auto& item : tf)
    {
        auto position = pos.find(item.first);
        auto idfValue = idf.find(item.first);

        if (position != pos.end() && idfValue != idf.end())
        {
            v[static_cast<size_t>(position->second)] =
                static_cast<float>(
                    item.second * idfValue->second);
        }
    }

    return v;
}

// -------------------- Save metadata --------------------

void saveMetadata(
    const vector<string>& movieIds,
    const vector<string>& movieTitles,
    const vector<string>& documents,
    const set<string>& vocab,
    const map<string, double>& idf)
{
    if (movieIds.size() != documents.size() ||
        movieTitles.size() != documents.size())
    {
        throw runtime_error("Movie metadata dimensions do not match.");
    }

    ofstream out(METADATA_FILE, ios::binary);

    if (!out)
        throw runtime_error("Cannot create " + METADATA_FILE);

    out.write(
        MAGIC.data(),
        static_cast<streamsize>(MAGIC.size()));

    if (!out)
        throw runtime_error("Failed writing metadata signature.");

    uint64_t movieCount = documents.size();
    uint64_t vocabCount = vocab.size();

    writeValue(out, movieCount);
    writeValue(out, vocabCount);

    for (size_t i = 0; i < documents.size(); ++i)
    {
        writeString(out, movieIds[i]);
        writeString(out, movieTitles[i]);
        writeString(out, documents[i]);
    }

    for (const string& word : vocab)
    {
        writeString(out, word);

        auto it = idf.find(word);

        if (it == idf.end())
            throw runtime_error("Missing IDF value.");

        writeValue(out, it->second);
    }
}

// -------------------- Load metadata --------------------

void loadMetadata(
    vector<string>& movieIds,
    vector<string>& movieTitles,
    vector<string>& documents,
    set<string>& vocab,
    map<string, int>& pos,
    map<string, double>& idf)
{
    ifstream in(METADATA_FILE, ios::binary);

    if (!in)
        throw runtime_error(
            "Cannot open metadata. Run --build first.");

    string signature(MAGIC.size(), '\0');

    in.read(
        signature.data(),
        static_cast<streamsize>(signature.size()));

    if (!in || signature != MAGIC)
        throw runtime_error(
            "Metadata signature mismatch. Rebuild the index.");

    uint64_t movieCount = 0;
    uint64_t vocabCount = 0;

    readValue(in, movieCount);
    readValue(in, vocabCount);

    if (movieCount == 0 ||
        movieCount > 100000000ULL ||
        vocabCount == 0 ||
        vocabCount > 100000000ULL)
    {
        throw runtime_error("Invalid dataset dimensions.");
    }

    movieIds.clear();
    movieTitles.clear();
    documents.clear();

    vocab.clear();
    pos.clear();
    idf.clear();

    movieIds.reserve(static_cast<size_t>(movieCount));
    movieTitles.reserve(static_cast<size_t>(movieCount));
    documents.reserve(static_cast<size_t>(movieCount));

    for (uint64_t i = 0; i < movieCount; ++i)
    {
        movieIds.push_back(readString(in));
        movieTitles.push_back(readString(in));
        documents.push_back(readString(in));
    }

    int position = 0;

    for (uint64_t i = 0; i < vocabCount; ++i)
    {
        string word = readString(in);

        double value = 0.0;

        readValue(in, value);

        if (!vocab.insert(word).second)
            throw runtime_error("Duplicate vocabulary word.");

        pos[word] = position++;

        idf[word] = value;
    }
}

// -------------------- Save vectors --------------------

void saveVectors(const vector<vector<float>>& vectors)
{
    ofstream out(VECTORS_FILE, ios::binary);

    if (!out)
        throw runtime_error("Cannot create " + VECTORS_FILE);

    uint64_t rows = vectors.size();

    uint64_t columns =
        rows ? vectors.front().size() : 0;

    writeValue(out, rows);
    writeValue(out, columns);

    for (const auto& row : vectors)
    {
        if (row.size() != columns)
            throw runtime_error(
                "TF-IDF vectors have inconsistent dimensions.");

        out.write(
            reinterpret_cast<const char*>(row.data()),
            static_cast<streamsize>(
                row.size() * sizeof(float)));

        if (!out)
            throw runtime_error("Failed writing TF-IDF vectors.");
    }
}

// -------------------- Load vectors --------------------

vector<vector<float>> loadVectors(
    size_t expectedRows,
    size_t expectedColumns)
{
    ifstream in(VECTORS_FILE, ios::binary);

    if (!in)
        throw runtime_error(
            "Cannot open vectors. Run --build first.");

    uint64_t rows = 0;
    uint64_t columns = 0;

    readValue(in, rows);
    readValue(in, columns);

    if (rows != expectedRows ||
        columns != expectedColumns)
    {
        throw runtime_error(
            "Saved vector dimensions do not match metadata. "
            "Run --build again.");
    }

    vector<vector<float>> vectors(
        static_cast<size_t>(rows),
        vector<float>(static_cast<size_t>(columns)));

    for (auto& row : vectors)
    {
        in.read(
            reinterpret_cast<char*>(row.data()),
            static_cast<streamsize>(
                row.size() * sizeof(float)));

        if (!in)
            throw runtime_error("Failed reading TF-IDF vectors.");
    }

    return vectors;
}

// -------------------- Build movie index --------------------

int buildIndex()
{
    auto totalStart = Clock::now();

    ifstream file(MOVIES_FILE);

    if (!file)
    {
        cerr << "Error: Cannot open "
             << MOVIES_FILE << '\n';

        return 1;
    }

    vector<string> movieIds;
    vector<string> movieTitles;
    vector<string> documents;

    string line;

    while (getline(file, line))
    {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();

        if (line.empty())
            continue;

        size_t firstTab = line.find('\t');

        if (firstTab == string::npos)
            continue;

        size_t secondTab =
            line.find('\t', firstTab + 1);

        if (secondTab == string::npos)
            continue;

        string movieId =
            line.substr(0, firstTab);

        string title =
            line.substr(
                firstTab + 1,
                secondTab - firstTab - 1);

        string document =
            line.substr(secondTab + 1);

        if (movieId.empty() ||
            title.empty() ||
            document.empty())
        {
            continue;
        }

        movieIds.push_back(movieId);

        movieTitles.push_back(title);

        // Include the movie title in searchable text.
        documents.push_back(title + " " + document);
    }

    file.close();

    if (documents.empty())
    {
        cerr << "Error: No movies loaded.\n";
        return 1;
    }

    cout << "Movies loaded: "
         << documents.size() << '\n';

    // -------------------- Preprocessing --------------------

    auto preprocessingStart = Clock::now();

    vector<vector<string>> tokenizedMovies(
        documents.size());

    set<string> vocab;

    map<string, int> df;

    for (size_t i = 0; i < documents.size(); ++i)
    {
        tokenizedMovies[i] = words(documents[i]);

        set<string> uniqueWords(
            tokenizedMovies[i].begin(),
            tokenizedMovies[i].end());

        for (const string& word : uniqueWords)
        {
            vocab.insert(word);

            df[word]++;
        }
    }

    if (vocab.empty())
    {
        cerr << "Error: Vocabulary is empty.\n";
        return 1;
    }

    map<string, int> pos;

    int position = 0;

    for (const string& word : vocab)
        pos[word] = position++;

    map<string, double> idf;

    const double N =
        static_cast<double>(documents.size());

    for (const string& word : vocab)
    {
        idf[word] =
            log(N / static_cast<double>(df[word]));
    }

    auto preprocessingEnd = Clock::now();

    cout << "Vocabulary size: "
         << vocab.size() << '\n';

    // -------------------- Vector generation --------------------

    auto vectorStart = Clock::now();

    vector<vector<float>> vectors;

    vectors.reserve(documents.size());

    for (const auto& tokens : tokenizedMovies)
    {
        vectors.push_back(
            makeTFIDFFromTokens(
                tokens,
                pos,
                idf,
                vocab.size()));
    }

    auto vectorEnd = Clock::now();

    // -------------------- Save files --------------------

    fs::create_directories(SAVE_DIR);

    fs::create_directories(SAVE_DIR + "/index");

    saveMetadata(
        movieIds,
        movieTitles,
        documents,
        vocab,
        idf);

    saveVectors(vectors);

    // -------------------- HNSW index creation --------------------

    initLibrary(0, LIB_LOGSTDERR, NULL);

    SpaceAngularDistance<float>* space =
        new SpaceAngularDistance<float>();

    ObjectVector dataSet;

    for (size_t i = 0; i < vectors.size(); ++i)
    {
        dataSet.push_back(
            space->CreateObjFromVect(
                static_cast<int>(i),
                -1,
                vectors[i]));
    }

    Index<float>* index = nullptr;

    auto indexStart = Clock::now();

    try
    {
        AnyParams indexParams({
            "efConstruction=50"
        });

        index =
            MethodFactoryRegistry<float>::Instance().CreateMethod(
                true,
                "hnsw",
                "custom",
                *space,
                dataSet);

        if (index == nullptr)
        {
            throw runtime_error(
                "NMSLIB could not create the HNSW index.");
        }

        index->CreateIndex(indexParams);

        index->SaveIndex(INDEX_FILE);
    }
    catch (const exception& e)
    {
        cerr << "Error building/saving HNSW index: "
             << e.what() << '\n';

        delete index;
        delete space;

        return 1;
    }

    auto indexEnd = Clock::now();

    delete index;
    delete space;

    auto totalEnd = Clock::now();

    auto ms = [](auto start, auto end)
    {
        return chrono::duration<double, milli>(
            end - start).count();
    };

    cout << "\nMovie index build completed.\n";

    cout << "Saved metadata: "
         << METADATA_FILE << '\n';

    cout << "Saved vectors: "
         << VECTORS_FILE << '\n';

    cout << "Saved HNSW: "
         << INDEX_FILE << '\n';

    cout << "\nBuild timings:\n";

    cout << "Tokenization + vocabulary + IDF: "
         << ms(preprocessingStart, preprocessingEnd)
         << " ms\n";

    cout << "TF-IDF vector generation: "
         << ms(vectorStart, vectorEnd)
         << " ms\n";

    cout << "HNSW index creation + save: "
         << ms(indexStart, indexEnd)
         << " ms\n";

    cout << "Total build time: "
         << ms(totalStart, totalEnd)
         << " ms\n";

    return 0;
}

// -------------------- Movie recommendation search --------------------

int searchMode()
{
    vector<string> movieIds;
    vector<string> movieTitles;
    vector<string> documents;

    set<string> vocab;

    map<string, int> pos;

    map<string, double> idf;

    auto loadStart = Clock::now();

    try
    {
        loadMetadata(
            movieIds,
            movieTitles,
            documents,
            vocab,
            pos,
            idf);
    }
    catch (const exception& e)
    {
        cerr << "Error loading metadata: "
             << e.what() << '\n';

        return 1;
    }

    // -------------------- Load vectors --------------------

    vector<vector<float>> vectors;

    try
    {
        vectors = loadVectors(
            documents.size(),
            vocab.size());
    }
    catch (const exception& e)
    {
        cerr << "Error loading vectors: "
             << e.what() << '\n';

        return 1;
    }

    // -------------------- Load HNSW index --------------------

    initLibrary(0, LIB_LOGSTDERR, NULL);

    SpaceAngularDistance<float>* space =
        new SpaceAngularDistance<float>();

    ObjectVector dataSet;

    for (size_t i = 0; i < vectors.size(); ++i)
    {
        dataSet.push_back(
            space->CreateObjFromVect(
                static_cast<int>(i),
                -1,
                vectors[i]));
    }

    Index<float>* index = nullptr;

    try
    {
        index =
            MethodFactoryRegistry<float>::Instance().CreateMethod(
                true,
                "hnsw",
                "custom",
                *space,
                dataSet);

        if (index == nullptr)
        {
            throw runtime_error(
                "NMSLIB could not create the HNSW index object.");
        }

        index->LoadIndex(INDEX_FILE);

        index->SetQueryTimeParams(
            AnyParams({"efSearch=30"}));
    }
    catch (const exception& e)
    {
        cerr << "Error loading HNSW index: "
             << e.what() << '\n';

        delete index;
        delete space;

        return 1;
    }

    auto loadEnd = Clock::now();

    cout << "Movie HNSW index loaded.\n";

    cout << "Movies: "
         << movieTitles.size()
         << " | Vocabulary: "
         << vocab.size() << '\n';

    cout << "Distance: Angular Distance\n";
    cout << "Search: HNSW\n";
    cout << "Unicode processing: ICU4C\n";

    cout << "Index load time: "
         << chrono::duration<double, milli>(
                loadEnd - loadStart).count()
         << " ms\n";

    cout << "\nEnter a movie title, genre, or description.\n";

    cout << "Type exit to stop.\n";

    // -------------------- Query loop --------------------

    string query;

    while (true)
    {
        cout << "\nMovie Query> ";

        if (!getline(cin, query))
            break;

        if (!query.empty() && query.back() == '\r')
            query.pop_back();

        if (query == "exit" ||
            query == "EXIT" ||
            query == "Exit")
        {
            break;
        }

        if (query.empty())
        {
            cout << "Please enter a non-empty query.\n";
            continue;
        }

        auto queryStart = Clock::now();

        vector<string> queryWords;

        vector<float> qVector;

        try
        {
            queryWords = words(query);

            bool found = false;

            for (const string& word : queryWords)
            {
                if (vocab.find(word) != vocab.end())
                {
                    found = true;
                    break;
                }
            }

            if (!found)
            {
                cout << "No matching words found in vocabulary.\n";
                continue;
            }

            qVector = makeTFIDFFromTokens(
                queryWords,
                pos,
                idf,
                vocab.size());

            // Avoid searching with a zero vector.
            double normSquared = 0.0;

            for (float value : qVector)
                normSquared += value * value;

            if (normSquared == 0.0)
            {
                cout << "Query has no useful TF-IDF terms.\n";
                continue;
            }
        }
        catch (const exception& e)
        {
            cerr << "Query preprocessing error: "
                 << e.what() << '\n';

            continue;
        }

        auto queryVectorEnd = Clock::now();

        Object* queryObj =
            space->CreateObjFromVect(
                -1,
                -1,
                qVector);

        unsigned k = 5;

        KNNQuery<float> queryResult(
            *space,
            queryObj,
            k);

        auto searchStart = Clock::now();

        try
        {
            index->Search(&queryResult);
        }
        catch (const exception& e)
        {
            cerr << "Search error: "
                 << e.what() << '\n';

            delete queryObj;

            continue;
        }

        auto searchEnd = Clock::now();

        // -------------------- Collect results --------------------

        KNNQueue<float>* result =
            queryResult.Result()->Clone();

        vector<pair<float, int>> results;

        while (!result->Empty())
        {
            int id = result->TopObject()->id();

            float distance = result->TopDistance();

            results.push_back({
                distance,
                id
            });

            result->Pop();
        }

        sort(results.begin(), results.end());

        // -------------------- Display recommendations --------------------

        cout << "\n====================================\n";
        cout << "       MOVIE RECOMMENDATIONS\n";
        cout << "====================================\n\n";

        if (results.empty())
        {
            cout << "No recommendations found.\n";
        }

        for (size_t i = 0; i < results.size(); ++i)
        {
            int movieIndex = results[i].second;

            if (movieIndex < 0 ||
                static_cast<size_t>(movieIndex) >= movieTitles.size())
            {
                continue;
            }

            cout << i + 1 << ". "
                 << movieTitles[
                        static_cast<size_t>(movieIndex)]
                 << '\n';

            cout << "Movie ID: "
                 << movieIds[
                        static_cast<size_t>(movieIndex)]
                 << '\n';

            cout << "Angular Distance: "
                 << results[i].first
                 << "\n\n";
        }

        cout << "------------------------------------\n";

        cout << "Query preprocessing + vector time: "
             << chrono::duration<double, milli>(
                    queryVectorEnd - queryStart).count()
             << " ms\n";

        cout << "HNSW search time: "
             << chrono::duration<double, milli>(
                    searchEnd - searchStart).count()
             << " ms\n";

        delete result;

        delete queryObj;
    }

    delete index;

    delete space;

    cout << "\nMovie recommendation session ended.\n";

    return 0;
}

// -------------------- Main function --------------------

int main(int argc, char* argv[])
{
    try
    {
        if (argc != 2)
        {
            cout << "Usage:\n";

            cout << "  ./build/uni_movie --build\n";

            cout << "  ./build/uni_movie --search\n";

            return 0;
        }

        string mode = argv[1];

        if (mode == "--build")
            return buildIndex();

        if (mode == "--search")
            return searchMode();

        cerr << "Unknown option: "
             << mode << '\n';

        cerr << "Use --build or --search.\n";

        return 1;
    }
    catch (const exception& e)
    {
        cerr << "Fatal error: "
             << e.what() << '\n';

        return 1;
    }
}
