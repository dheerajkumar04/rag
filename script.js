const express = require("express");
const mongoose = require("mongoose");
const cors = require("cors");
const path = require("path");

const app = express();

app.use(cors());
app.use(express.json());

// Serve static files
app.use(express.static(__dirname));

mongoose.connect("mongodb://localhost:27017/simpleDB");

const User = mongoose.model("User", {
  username: String,
  password: String
});

app.post("/login", async (req, res) => {
  try {
    const { username, password } = req.body;

    // Find user in DB
    const user = await User.findOne({ username: username });

    if (!user) {
      return res.json({ success: false, message: "User not found" });
    }

    if (user.password !== password) {
      return res.json({ success: false, message: "Wrong password" });
    }

    res.json({ success: true });

  } catch (error) {
    console.log(error);
    res.json({ success: false, message: "Server error" });
  }
});


app.listen(3000, () => {
  console.log("Server running at http://localhost:3000");
});
