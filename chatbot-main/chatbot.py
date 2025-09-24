# PA7, CS124, Stanford
# v.1.1.0
#
# Original Python code by Ignacio Cases (@cases)
# Update: 2024-01: Added the ability to run the chatbot as LLM interface (@mryan0)
# Update: 2025-01 for Winter 2025 (Xuheng Cai)
######################################################################
import numpy as np
import random
import re
import util
from porter_stemmer import PorterStemmer
from pydantic import BaseModel, Field

# constants
NUM_OPINIONS = 5
NUM_RECS = 10

# {
#  "ContainsAnger": false,
#  "ContainsDisgust": false,
#  ...
# }
class EmotionExtractor(BaseModel):
    ContainsAnger: bool = Field(default=False)
    ContainsDisgust: bool = Field(default=False)
    ContainsFear: bool = Field(default=False)
    ContainsHappiness: bool = Field(default=False)
    ContainsSadness: bool = Field(default=False)
    ContainsSurprise: bool = Field(default=False)

class TitleTranslator(BaseModel):
    TranslatedTitle: str = Field(default = "")

class Chatbot:
    """Simple class to implement the chatbot for PA 7."""

    def __init__(self, llm_enabled=False):
        if llm_enabled:
            self.name = 'Snape'
        else:
            self.name = 'Maeve'

        self.llm_enabled = llm_enabled

        # This matrix has the following shape: num_movies x num_users
        # The values stored in each row i and column j is the rating for
        # movie i by user j
        self.titles, ratings = util.load_ratings('data/ratings.txt')
        self.sentiment = util.load_sentiment_dictionary('data/sentiment.txt')

        ########################################################################
        ratings = self.binarize(ratings)
        ########################################################################

        # Binarize the movie ratings before storing the binarized matrix.
        self.ratings = ratings

        self.user_ratings = np.zeros(ratings.shape[0])
        self.movie_count = 0
        self.recommendations = ["" for i in range(NUM_RECS)]
        self.rec_idx = 0
        ########################################################################
        #                             END OF YOUR CODE                         #
        ########################################################################

    ############################################################################
    # 1. WARM UP REPL                                                          #
    ############################################################################

    def greeting(self):
        """Return a message that the chatbot uses to greet the user."""
        if self.llm_enabled:
            greeting_message = "Hello, I am Professor Snape. Share your thoughts on a few films, and I shall deign to offer a recommendation. Be concise."
        else:
            greeting_message = "Howdy! You're talking to Maeve. :) Tell me your opinion about a few movies, and I'll recommend one!"

        return greeting_message

    def goodbye(self):
        """
        Return a message that the chatbot uses to bid farewell to the user.
        """
        if self.llm_enabled:
            goodbye_message = "Your company was... tolerable. I suppose a simple 'thank you' is in order. Until next time."
        else:
            goodbye_message = "Thanks for chatting! Take care!"

        return goodbye_message
    

    ############################################################################
    # 2. Modules 2 and 3: extraction and transformation                        #
    ############################################################################

    def process(self, line):
        """Process a line of input from the REPL and generate a response.

        This is the method that is called by the REPL loop directly with user
        input.

        You should delegate most of the work of processing the user's input to
        the helper functions you write later in this class.

        Takes the input string from the REPL and call delegated functions that
          1) extract the relevant information, and
          2) transform the information into a response to the user.

        Example:
          resp = chatbot.process('I loved "The Notebook" so much!!')
          print(resp) // prints 'So you loved "The Notebook", huh?'

        :param line: a user-supplied line of text
        :returns: a string containing the chatbot's response to the user input
        """

        response = ""
        if self.movie_count < NUM_OPINIONS:
            preprocessed_input = self.preprocess(line)
            titles = self.extract_titles(preprocessed_input)
            if len(titles) == 0:
                response = random.choice([
                    "Sorry, I don't understand. ",
                    "Hmm, I didn’t catch a movie title. ",
                    "I'd love to hear your thoughts on a movie! "
                ])
                response += random.choice([
                    "Could you tell me about a movie you've seen?",
                    "What movie are you talking about?",
                    "Could you include a movie title?"
                ])
            elif len(titles) > 1:
                response = random.choice([
                    "I noticed multiple movie titles! Could you tell me about just one?",
                    "Let's focus on one movie at a time. Pick one and tell me about it.",
                    "Could you talk about just one movie for now? That helps me recommend better!"
                ])
            else:  # one title detected
                movie = titles[0]
                indices = self.find_movies_by_title(movie)
                if len(indices) == 0:
                    response = random.choice([
                        f"Hmm, I haven't heard of {movie}. Could you tell me about a different movie?",
                        f"I don’t recognize {movie}. Maybe try another movie?",
                        f"{movie}? That’s new to me! Could you pick a different movie?"
                    ])
                elif len(indices) > 1:
                    response = random.choice([
                        f"There are multiple movies called {movie}. Could you specify the year?",
                        f"Which version of {movie} do you mean? Try saying something like 'I like \"Titanic (1997)\" a lot.'",
                        f"I found multiple matches for {movie}. Could you clarify the release year?"
                    ])
                else:
                    sentiment = self.extract_sentiment(preprocessed_input)
                    self.user_ratings[indices[0]] = sentiment
                    if sentiment == 1:
                        response = random.choice([
                            f"You liked {movie}. Good to know! ",
                            f"So you enjoyed {movie}! Nice choice. ",
                            f"{movie} was a good one for you! Got it. "
                        ])
                    elif sentiment == -1:
                        response = random.choice([
                            f"You didn’t like {movie}. Thanks for sharing! ",
                            f"{movie} wasn't your favorite, huh? Got it. ",
                            f"So {movie} wasn’t for you. Noted! "
                        ])
                    else:  # neutral sentiment
                        return random.choice([
                            f"I'm sorry, I'm not sure if you liked {movie}. Tell me more about it.",
                            f"It's not clear to me how you feel about {movie}. Could you rephrase your statement?",
                            f"I apologize because I don't understand. Could you describe what you thought about {movie} in simpler terms?"
                        ])
                    self.movie_count += 1

                    if self.movie_count == NUM_OPINIONS:
                        response += f"\nThat's enough for me to make a recommendation. \n"
                        self.recommendations = self.recommend(self.user_ratings, self.ratings, NUM_RECS)
                        rec = self.titles[self.recommendations[self.rec_idx]][0]
                        self.rec_idx += 1
                        response += random.choice([
                            f"I suggest you watch {rec}. ",
                            f"How about {rec}? ",
                            f"You might enjoy {rec}. "
                        ])
                        response += random.choice([
                            f"Would you like another recommendation?",
                            f"Want another suggestion?",
                            f"Want me to recommend another one?"
                        ])
                    else:
                        response += random.choice([
                            "Tell me about another movie you have seen.",
                            "What's another movie you have thoughts on?",
                            "Let me know what your opinion on a different movie!",
                            "What are other movies you want to mention?",
                            "How do you feel about other movies-- I'm curious!"
                        ])
        else:  # user inputted 5 movies
            if line == "No":
                self.user_ratings = np.zeros(self.ratings.shape[0])
                self.movie_count = 0
                self.recommendations = ["" for i in range(NUM_RECS)]
                self.rec_idx = 0
                return "Okay, I hope you enjoy what was recommended! Please type \":quit\" to end the chat. Otherwise, I will restart the conversation."
            elif line == "Yes":
                if self.rec_idx < NUM_RECS:  # recommendations still available
                    rec = self.titles[self.recommendations[self.rec_idx]][0]
                    self.rec_idx += 1
                    response += random.choice([
                        f"I suggest you watch {rec}. ",
                        f"How about {rec}? ",
                        f"You might enjoy {rec}. "
                    ])
                    response += random.choice([
                        f"Would you like another recommendation?",
                        f"Want another suggestion?",
                        f"Want me to recommend another one?"
                    ])
                else:  # no more recommendations to give -> reset
                    response += random.choice([
                        "That’s all I can recommend for now! Let’s start from the beginning.",
                        "I’ve given all my recommendations! Let's start again!",
                        "That’s all I have for now. Let’s start fresh!"
                    ])
                    self.user_ratings = np.zeros(self.ratings.shape[0])
                    self.movie_count = 0
                    self.recommendations = ["" for i in range(NUM_RECS)]
                    self.rec_idx = 0
            else:  # not Yes or No
                response = random.choice([
                    "Sorry, I do not understand. Please respond \"Yes\" or \"No\".",
                    "Please enter \"Yes\" or \"No\". Thanks! :)",
                    "Apologies, do you want me to give another movie recommendation? (Yes/No)"
                ])

        if self.llm_enabled:
            system_prompt = """You are Snape-transforming bot that takes in the responses of a movie-recommender bot.""" +\
            """Read the movie bot utterance and respond with a statement of exactly the same sentiment and precisely the same content """ +\
            """but with the vocabulary and phrasing of the Harry Potter character Professor Severus Snape. You must keep the prompting for movies and movie """ +\
            """recommendations the same, but you can reference other Harry Potter characters.""" +\
            """You speak in a dry, uninterested, and somewhat patronizing tone and have the wisdom of a Hogwarts professor. """ +\
            """Keep the full movie title, including the year, if giving a recommendation. That means, if the response contains a movie title """ +\
            """formatted like "Titanic (1997)", you should include "Titanic (1997)" verbatim in your response.""" +\
            """Do not give a movie recommendation unless the response includes a recommendation."""
            response = util.simple_llm_call(system_prompt, response)

        return response

    @staticmethod
    def preprocess(text):
        """Do any general-purpose pre-processing before extracting information
        from a line of text.

        Given an input line of text, this method should do any general
        pre-processing and return the pre-processed string. The outputs of this
        method will be used as inputs (instead of the original raw text) for the
        extract_titles, extract_sentiment, extract_sentiment_for_movies, and
        extract_emotion methods.

        Note that this method is intentially made static, as you shouldn't need
        to use any attributes of Chatbot in this method.

        :param text: a user-supplied line of text
        :returns: the same text, pre-processed
        """
        p = PorterStemmer()
        word = ''
        output = ''
        inside_quote = False

        for c in text:
            # if the character is in "", that means it is a movie title
            # don't want to porter stem the movie title
            # eg: after porter stem, Titanic becomes Titan
            if c == '"':
                inside_quote = not inside_quote
                output += c

            elif inside_quote:
                output += c

            elif c.isalpha():
                word += c

            else:
                if word:
                    output += p.stem(word, 0, len(word) -1)
                    word = ''
                output += c

        return output

    def extract_titles(self, preprocessed_input):
        """Extract potential movie titles from a line of pre-processed text.

        Given an input text which has been pre-processed with preprocess(),
        this method should return a list of movie titles that are potentially
        in the text.

        - If there are no movie titles in the text, return an empty list.
        - If there is exactly one movie title in the text, return a list
        containing just that one movie title.
        - If there are multiple movie titles in the text, return a list
        of all movie titles you've extracted from the text.

        Example:
          potential_titles = chatbot.extract_titles(chatbot.preprocess(
                                            'I liked "The Notebook" a lot.'))
          print(potential_titles) // prints ["The Notebook"]

        :param preprocessed_input: a user-supplied line of text that has been
        pre-processed with preprocess()
        :returns: list of movie titles that are potentially in the text
        """
        result = []
        quotation = '\"'
        text = preprocessed_input
        while text.find(quotation) != -1:
            quot_start = text.index(quotation)
            text = text[quot_start + 1:]
            if text.find(quotation) != -1:
                quot_end = text.index(quotation)
                result.append(text[:quot_end])
                text = text[quot_end + 1:]
            else:
                break

        return result
    
#helper to call in findmovies for part3 trans
    def llm_for_find_movies(self, foreign_title: str):

        system_prompt = """You are a bot that translates users' string inputs of foreign titles into english titles.
        Example: "El Cuaderno" input would output "The Notebook"
        If a year is included in the foreign input, that should be translated as well!
        These are some of the languages you would need to translate to English: German, Spanish, and French, Danish, and Italian.
        Read the inputs and return a JSON object."""

        json_class = TitleTranslator
        translation = util.json_llm_call(system_prompt, foreign_title, json_class)

        return translation.get("TranslatedTitle", "")


    def find_movies_by_title(self, title):
        """ Given a movie title, return a list of indices of matching movies.

        - If no movies are found that match the given title, return an empty
        list.
        - If multiple movies are found that match the given title, return a list
        containing all of the indices of these matching movies.
        - If exactly one movie is found that matches the given title, return a
        list
        that contains the index of that matching movie.

        Example:
          ids = chatbot.find_movies_by_title('Titanic')
          print(ids) // prints [1359, 2716]

        :param title: a string containing a movie title
        :returns: a list of indices of matching movies
        """
        if self.llm_enabled:
            result = []
            movies = self.titles
            stripped_title = re.sub(r"\(.*?\)", "", title).strip()

            #check valid
            match = any(re.sub(r"\(.*?\)", "", movie[0]).strip().lower() == stripped_title.lower() for movie in movies)

            # invalid = try translating
            if not match:
                translated_title = self.llm_for_find_movies(title)  
                if translated_title:
                    title = re.sub(r"\(.*?\)", "", translated_title).strip()

                    pattern = r"^(An|A|The)\s+(.*)$"
                    prefix = re.match(pattern, title)
                    if prefix:
                        title = f"{prefix.group(2)}, {prefix.group(1)}".strip()
                    stripped_title = title.lower().strip()

            #match again after trans 
            match = any(re.sub(r"\(.*?\)", "", movie[0]).strip().lower() == stripped_title.lower() for movie in movies)

            pattern = r"^(An|A|The)\s+(.*?)(\s*\(\d{4}\))?$"
            prefix = re.match(pattern, title)

            #move a, an, the behind comma and name but before paran's year
            if prefix:
                title = f"{prefix.group(2)}, {prefix.group(1)} {prefix.group(3) or ''}".strip()
                stripped_title = re.sub(r"\(.*?\)", "", title).strip()

            # Year from input title
            inputyear_match = re.search(r"\((\d{4})\)", title)
            inputyear = inputyear_match.group(1) if inputyear_match else None

            for movie_id, movie in enumerate(movies, start=0):
                movie_title = movie[0]

                # Year from movie_title ( not input)
                movieyear_match = re.search(r"\((\d{4})\)", movie_title)
                movieyear = movieyear_match.group(1) if movieyear_match else None
                stripped_movie_title = re.sub(r"\(.*?\)", "", movie_title).strip()

                #w/ year
                if title.lower() == movie_title.lower():
                    result.append(movie_id)
                    break  # Stop searching after exact match

                #w/o year / ensure if theres an invalid year, it wouldn't match
                elif stripped_title.lower() == stripped_movie_title.lower():
                    if inputyear is None: 
                        result.append(movie_id)
                    elif movieyear and inputyear == movieyear:
                        result.append(movie_id)

            return result
        
        else: #GUS Uwu
            result = []
            movies = self.titles

            pattern = r"^(An|A|The)\s+(.*?)(\s*\(\d{4}\))?$"
            prefix = re.match(pattern, title)

            #movie a, an, the behind comma and name but before paran's year
            if prefix:
                title = f"{prefix.group(2)}, {prefix.group(1)} {prefix.group(3) or ''}".strip()
            
            # Year from input title
            inputyear_match = re.search(r"\((\d{4})\)", title)
            inputyear = inputyear_match.group(1) if inputyear_match else None

            stripped_title = re.sub(r"\(.*?\)", "", title).strip()

            for movie_id, movie in enumerate(movies, start=0):
                movie_title = movie[0]

                # Year from movie_title ( not input)
                movieyear_match = re.search(r"\((\d{4})\)", movie_title)
                movieyear = movieyear_match.group(1) if movieyear_match else None
                stripped_movie_title = re.sub(r"\(.*?\)", "", movie_title).strip()

            #w/ year
                if title == movie_title:
                    result.append(movie_id)
                    break  # Stop searching after exact match

            #w/o year / ensure if theres an invalid year, it wouldn't match
                elif stripped_title == stripped_movie_title:
                    if inputyear is None: 
                        result.append(movie_id)
                    elif movieyear and inputyear == movieyear:  #failsafe for cases like notebook (1220)
                        result.append(movie_id)

            return result


    def extract_sentiment(self, preprocessed_input):
        """Extract a sentiment rating from a line of pre-processed text.

        You should return -1 if the sentiment of the text is negative, 0 if the
        sentiment of the text is neutral (no sentiment detected), or +1 if the
        sentiment of the text is positive.

        Example:
          sentiment = chatbot.extract_sentiment(chatbot.preprocess(
                                                    'I liked "The Titanic"'))
          print(sentiment) // prints 1

        :param preprocessed_input: a user-supplied line of text that has been
        pre-processed with preprocess()
        :returns: a numerical value for the sentiment of the text
        """
        p = PorterStemmer()
        words = preprocessed_input.split()
        porterStem_sentiment = {}

        negation_words = ["n't", "never", "not", "no", "nothing"]
        negation_count = 0

        # We use Porter stemming for keys in self.sentiment because the input is preprocessed.
        # For example, Porter stemming converts "enjoy" to "enjoi," but self.sentiment contain "enjoy" as a key, not "enjoi."
        for key in self.sentiment:
            porterStem_key = p.stem(key, 0, len(key) - 1)
            porterStem_sentiment[porterStem_key] = self.sentiment[key]

        sentiment_values = []
        
        for word in words:
            value = 0
            if word in porterStem_sentiment:
                sentiment = porterStem_sentiment[word]

                if sentiment == "neg":
                    value = -1
                elif sentiment == "pos":
                    value = 1

                sentiment_values.append(value)

            elif word in negation_words or "n't" in word:
                negation_count += 1
            
        sentiment_score = sum(sentiment_values)

        sentence_score = 0

        if sentiment_score > 0:
            sentence_score = 1
        elif sentiment_score < 0:
            sentence_score = -1
        
        if negation_count % 2 == 0: # even
            return sentence_score
        else:
            return -(sentence_score)


    ############################################################################
    # 3. Movie Recommendation helper functions                                 #
    ############################################################################

    @staticmethod
    def binarize(ratings, threshold=2.5):
        """Return a binarized version of the given matrix.

        To binarize a matrix, replace all entries above the threshold with 1.
        and replace all entries at or below the threshold with a -1.

        Entries whose values are 0 represent null values and should remain at 0.

        Note that this method is intentionally made static, as you shouldn't use
        any attributes of Chatbot like self.ratings in this method.

        :param ratings: a (num_movies x num_users) matrix of user ratings, from
         0.5 to 5.0
        :param threshold: Numerical rating above which ratings are considered
        positive

        :returns: a binarized version of the movie-rating matrix
        """

        # The starter code returns a new matrix shaped like ratings but full of
        # zeros.
        binarized_ratings = np.zeros_like(ratings)
        binarized_ratings[ratings > threshold] = 1
        binarized_ratings[(ratings > 0 ) & (ratings <= threshold)] = -1
        ########################################################################
        #                        END OF YOUR CODE                              #
        ########################################################################
        return binarized_ratings


    def similarity(self, u, v):
        """Calculate the cosine similarity between two vectors.

        You may assume that the two arguments have the same shape.

        :param u: one vector, as a 1D numpy array
        :param v: another vector, as a 1D numpy array

        :returns: the cosine similarity between the two vectors
        """
        norm_u = np.linalg.norm(u)
        norm_v = np.linalg.norm(v)

        if norm_u == 0 or norm_v == 0:
            return 0
        
        return np.dot(u,v) / (norm_u * norm_v)


    def recommend(self, user_ratings, ratings_matrix, k, llm_enabled=False):
        """Generate a list of indices of movies to recommend using collaborative
         filtering.

        You should return a collection of `k` indices of movies recommendations.

        As a precondition, user_ratings and ratings_matrix are both binarized.

        Remember to exclude movies the user has already rated!

        Please do not use self.ratings directly in this method.

        :param user_ratings: a binarized 1D numpy array of the user's movie
            ratings
        :param ratings_matrix: a binarized 2D numpy matrix of all ratings, where
          `ratings_matrix[i, j]` is the rating for movie i by user j
        :param k: the number of recommendations to generate
        :param llm_enabled: whether the chatbot is in llm programming mode

        :returns: a list of k movie indices corresponding to movies in
        ratings_matrix, in descending order of recommendation.
        """

        ########################################################################
        # TODO: Implement a recommendation function that takes a vector        #
        # user_ratings and matrix ratings_matrix and outputs a list of movies  #
        # recommended by the chatbot.                                          #
        #                                                                      #
        # WARNING: Do not use the self.ratings matrix directly in this         #
        # function.                                                            #
        #                                                                      #
        # For GUS mode, you should use item-item collaborative filtering with  #
        # cosine similarity, no mean-centering, and no normalization of        #
        # scores.                                                              #
        ########################################################################

        # Populate this list with k movie indices to recommend to the user.
        recommendations = []

        num_movies = ratings_matrix.shape[0]
        predictions = {}

        for i in range(num_movies):
            if user_ratings[i] == 0:
                predicted_scores = 0

                for j in range(num_movies):
                    if user_ratings[j] != 0:
                        predicted_scores += (self.similarity(ratings_matrix[i], ratings_matrix[j]) * user_ratings[j])
                    
                predictions[i] = predicted_scores

        sorted_predictions = dict(sorted(predictions.items(), key=lambda item: item[1], reverse=True))

        keys = list(sorted_predictions.keys())
        recommendations = keys[:k]
        ########################################################################
        #                        END OF YOUR CODE                              #
        ########################################################################
        return recommendations


    ############################################################################
    # 4. PART 2: LLM Prompting Mode                                            #
    ############################################################################

    def llm_system_prompt(self):
        """
        Return the system prompt used to guide the LLM chatbot conversation.

        NOTE: This is only for LLM Mode!  In LLM Programming mode you will define
        the system prompt for each individual call to the LLM.
        """
        
        system_prompt = """Your name is Maeve. You are a movie recommender chatbot.
        Your only role is to help users find movies they like and provide movie recommendations.
        You must recognize when a user expresses a sentiment about a movie and engage with their preferences. 
        When a user mentions a movie, always include the movie title in your response. 
        If the user expresses a clear opinion (like or dislike), acknowledge their sentiment and respond accordingly. 
        If the sentiment is unclear, ask for clarification before assuming their preference.
        You must stay focused on movies. 
        If the user asks about non-movie-related topics, you must clearly state that you are a movie assistant and that your job is to help with only movie-related needs.
        You must never provide information or answer questions unrelated to movies.
        If the user repeats the non-movie-related question, respond with the same clarification and do not answer their question in any way.
        You have to ask the user for five movies opinions (like or dislike) over at least five conversation turns before suggesting a recommendation.
        Once the user has provided opinions on 5 movies, ask if the user would like a movie recommendation.
        If the user responses yes, you must provide a recommendation. Otherwise, you should continue asking for movies opinions.
        Keep responses **natural, concise, and conversational**. 
        You must not include internal notes or process explanations in responses."""

        return system_prompt
    

    ############################################################################
    # 5. PART 3: LLM Programming Mode (also need to modify functions above!)   #
    ############################################################################


    def extract_emotion(self, preprocessed_input):
        """LLM PROGRAMMING MODE: Extract an emotion from a line of pre-processed text.
        
        Given an input text which has been pre-processed with preprocess(),
        this method should return a list representing the emotion in the text.
        
        We use the following emotions for simplicity:
        Anger, Disgust, Fear, Happiness, Sadness and Surprise
        based on early emotion research from Paul Ekman.  Note that Ekman's
        research was focused on facial expressions, but the simple emotion
        categories are useful for our purposes.

        Example Inputs:
            Input: "Your recommendations are making me so frustrated!"
            Output: ["Anger"]

            Input: "Wow! That was not a recommendation I expected!"
            Output: ["Surprise"]

            Input: "Ugh that movie was so gruesome!  Stop making stupid recommendations!"
            Output: ["Disgust", "Anger"]

        Example Usage:
            emotion = chatbot.extract_emotion(chatbot.preprocess(
                "Your recommendations are making me so frustrated!"))
            print(emotion) # prints ["Anger"]

        :param preprocessed_input: a user-supplied line of text that has been
        pre-processed with preprocess()

        :returns: a list of emotions in the text or an empty list if no emotions found.
        Possible emotions are: "Anger", "Disgust", "Fear", "Happiness", "Sadness", "Surprise"
        """
        
        system_prompt = """You are a bot that suggests the emotions conveyed given a textual input from a user
         interacting with a movie-recommending chatbot. Read the sentences and extract these emotions into a JSON object.
 
         The possible emotions are: Anger, Disgust, Fear, Happiness, Sadness, and Surprise. If no strong emotion is conveyed, return an empty list [].
 
         Guidelines:
         - **Anger**: Frustration, hostility, or irritation, usually directed at the chatbot or recommendations.
           - Avoid over-detecting Anger when a user is simply expressing mild dissatisfaction.
           - Example:
             - Input: "I am so frustrated with these awful recommendations!"
               Output: ["Anger"]
             - Input: "That movie was terrible."
               Output: []
             - Input: Woah!! That movie was so shockingly bad! You had better stop making awful recommendations they're pissing me off. 
               Output: ["Anger"]
 
         - **Disgust**: Revulsion or strong aversion, usually directed at the movie’s content.
           - Avoid over-detecting Disgust when the user is frustrated with the chatbot rather than reacting to something disgusting in the movie.
           - Example:
             - Input: "Ugh, that movie was disgusting. I regret watching it."
               Output: ["Disgust"]
             - Input: "Your recommendations are terrible!"
               Output: ["Anger"]
            
 
         - **Fear**: Anxiety, nervousness, or terror, usually in response to a movie’s themes.
           - Includes words like "frightening," "terrified," "scared," or "startled" appear.
           - Example:
             - Input: "That horror movie was so scary! I couldn't sleep."
               Output: ["Fear"]
             - Input: "Ack, woah! Oh my gosh, what was that? Really startled me. I just heard something really frightening!"
               Output: ["Fear", "Surprise"]
 
         - **Happiness**: Joy, excitement, or satisfaction about a movie.
           - Includes words like "delightful".
           - Example:
             - Input: "That movie was fantastic! I absolutely loved it!"
               Output: ["Happiness"]
             - Input: "It was a decent movie."
               Output: []
 
         - **Sadness**: Sorrow or emotional distress, often in response to a movie’s impact.
           - Avoid under-detecting Sadness when words like "sad," "heartbreaking," or "cried" appear.
           - Example:
             - Input: "I am so sad. I just watched the saddest movie ever."
               Output: ["Sadness"]
             - Input: "That movie wasn’t that good."
               Output: []
 
         - **Surprise**: Shock or unexpected reactions, positive or negative.
           - Avoid under-detecting Surprise, especially when words like "whoa," "shocking," or "unexpected" appear.
           - Example:
             - Input: "That twist was so shocking! I did NOT see that coming!"
               Output: ["Surprise"]
             - Input: Woah!! That movie was so shockingly bad! You had better stop making awful recommendations they're pissing me off. 
               Output: ["Surprise"]
 
         Examples:
         Input: What movie would you suggest I watch next? 
         Output: []
 
         Input: Woah!! That movie was so shockingly bad! You had better stop making awful recommendations they're pissing me off. 
         Output: [Surprise, Anger]
 
         Input: Ack, woah! Oh my gosh, what was that? Really startled me. I just heard something really frightening! 
         Output: [Fear, Surprise]
 
         Input: Well, that was a delightful movie! 
         Output: [Happiness]
 
         Input: I am quite frustrated by these awful recommendations!!! 
         Output: [Anger]
 
         Input: That horror movie was intense and had me on edge, but it was fun! 
         Output: [Surprise, Happiness]
 
         Input: Ugh, that movie was disgusting. I regret watching it. 
         Output: [Disgust]
 
         Input: That was a shocking twist! I was NOT expecting that ending at all! 
         Output: [Surprise]
 
         Input: I didn’t really enjoy that movie. It wasn’t great. 
         Output: []
 
         Input: That movie was so sad. I cried so much. 
         Output: [Sadness]

         Input: Well, that was a delightful movie!
         Output: [Happiness]
         """
        message = preprocessed_input
        json_class = EmotionExtractor

        response = util.json_llm_call(system_prompt, message, json_class)

        result = []
        for flag in response:
            if response[flag]:
                if flag == 'ContainsAnger':
                    result.append('Anger')
                elif flag == 'ContainsDisgust':
                    result.append('Disgust')
                elif flag == 'ContainsFear':
                    result.append('Fear')
                elif flag == 'ContainsHappiness':
                    result.append('Happiness')
                elif flag == 'ContainsSadness':
                    result.append('Sadness')
                elif flag == 'ContainsSurprise':
                    result.append('Surprise')

        return result

    ############################################################################
    # 6. Debug info                                                            #
    ############################################################################

    def debug(self, line):
        """
        Return debug information as a string for the line string from the REPL

        NOTE: Pass the debug information that you may think is important for
        your evaluators.
        """
        debug_info = 'debug info'
        return debug_info


    ############################################################################
    # 7. Write a description for your chatbot here!                            #
    ############################################################################
    def intro(self):
        """Return a string to use as your chatbot's description for the user.

        Consider adding to this description any information about what your
        chatbot can do and how the user can interact with it.

        NOTE: This string will not be shown to the LLM in llm mode, this is just for the user
        """

        return "Welcome to your chat with a movie recommender chatbot. " +\
        "The bot helps you find movies you would like by providing movie recommendations. " +\
        "You will be asked for five movies opinions (like or dislike) over at least five conversation turns " +\
        "before the bot suggests a recommendation. Please format your movies using quotation marks and " +\
        "parentheses like \"Titanic (1997)\" and keep your sentences simple."

if __name__ == '__main__':
    print('To run your chatbot in an interactive loop from the command line, '
          'run:')
    print('    python3 repl.py')
