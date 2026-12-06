#ifndef AST_H
#define AST_H

#include <memory>
#include <cmath>
#include <stdexcept>

// Custom exception types
class ParseError : public std::exception {
    std::string msg_;
public:
    explicit ParseError(const std::string& msg) : msg_(msg) {}
    const char* what() const noexcept override { return msg_.c_str(); }
};

class DivisionByZeroError : public std::exception {
    std::string msg_;
public:
    explicit DivisionByZeroError(const std::string& msg) : msg_(msg) {}
    const char* what() const noexcept override { return msg_.c_str(); }
};

// --- AST Node hierarchy ---

class AstNode {
public:
    virtual ~AstNode() = default;
    virtual double evaluate() const = 0;
};

// Unary number literal
class NumberNode : public AstNode {
    double value_;
public:
    explicit NumberNode(double v) : value_(v) {}
    double evaluate() const override { return value_; }
};

// Binary operations
class BinaryOpNode : public AstNode {
    enum Op { Add, Sub, Mul, Div, Pow };
    Op op_;
    std::unique_ptr<AstNode> lhs_;
    std::unique_ptr<AstNode> rhs_;

public:
    BinaryOpNode(Op op, std::unique_ptr<AstNode> lhs, std::unique_ptr<AstNode> rhs)
        : op_(op), lhs_(std::move(lhs)), rhs_(std::move(rhs)) {}

    double evaluate() const override {
        double l = lhs_->evaluate();
        double r = rhs_->evaluate();
        switch (op_) {
            case Add: return l + r;
            case Sub: return l - r;
            case Mul: return l * r;
            case Div:
                if (r == 0.0) throw DivisionByZeroError("Division by zero");
                return l / r;
            case Pow: return std::pow(l, r);
        }
        return 0.0;
    }
};

#endif // AST_H
